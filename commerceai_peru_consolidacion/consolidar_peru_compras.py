#!/usr/bin/env python3
"""Descarga opcional y consolida órdenes PERÚ COMPRAS 2022-2025.
Python 3.10+; sin dependencias externas; preserva CSV originales.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen

BASE = 'https://www.datosabiertos.gob.pe/dataset/%C3%B3rdenes-de-compra-realizadas-trav%C3%A9s-de-los-cat%C3%A1logos-electr%C3%B3nicos-central-de-compras'
ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'datos_originales'
OUT = ROOT / 'salidas'
EXPECTED_MONTHS = [f'{y}-{m:02d}' for y in range(2022,2026) for m in range(1,13)]
REFERENCES = {f'{y}-{m:02d}': f'{BASE}-{(y-2022)*12+m-1 + (1 if (y,m)>=(2022,5) else 0)}' for y in range(2022,2026) for m in range(1,13)}
# Indices oficiales se toman directamente de los enlaces compartidos (2022-01=0; 2022-05=5; 2025-12=48).
REFERENCES = {f'{y}-{m:02d}': f'{BASE}-{idx}' for idx, (y,m) in enumerate([(y,m) for y in range(2022,2026) for m in range(1,13)],start=0)}
for key in list(REFERENCES):
    y,m=map(int,key.split('-'))
    idx=(y-2022)*12+m-1+(1 if (y,m)>=(2022,5) else 0)
    REFERENCES[key]=f'{BASE}-{idx}'

class LinkParser(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag == 'a':
            d=dict(attrs)
            if d.get('href'): self.links.append((d['href'],d.get('download','')))

def get(url, timeout=35):
    req=Request(url,headers={'User-Agent':'Mozilla/5.0 (compatible; AcademicResearch/1.0)','Accept':'text/html,text/csv,application/octet-stream,*/*'})
    with urlopen(req,timeout=timeout) as resp:
        b=resp.read(100*1024*1024+1)
        if len(b)>100*1024*1024: raise ValueError('Recurso supera el límite de 100 MiB; descargar manualmente')
        return b, resp.headers.get('Content-Type',''),resp.geturl()

def download_month(month):
    """Busca el CSV en la ficha oficial; algunos portales bloquean descargas automatizadas."""
    start=REFERENCES[month]
    try:
        body,ct,base=get(start)
        if not ('html' in ct.lower() or body[:100].lower().find(b'<html')!=-1):
            return body,base
        p=LinkParser();p.feed(body.decode('utf-8',errors='replace'))
        links=[urljoin(base,u) for u,_ in p.links]
        def rank(u):
            x=unquote(u).lower()
            return (('csv' in x)*5 + ('download' in x)*3 + ('resource' in x)*1)
        candidates=sorted(dict.fromkeys(u for u in links if u.startswith('https://') and
                        ('.csv' in unquote(u).lower() or '/download' in u.lower() or '/sites/default/files/' in u.lower())),key=rank,reverse=True)
        for u in candidates[:16]:
            try:
                b,typ,final=get(u)
                if b[:256].lower().find(b'<html')==-1 and (b'FECHA_' in b[:1000] or 'csv' in typ.lower()):
                    return b,final
            except Exception: continue
        raise ValueError('No fue posible localizar un CSV descargable en la ficha oficial')
    except Exception as exc:
        raise RuntimeError(f'{month}: {exc}. Descarga este mes manualmente desde {start}') from exc

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read_rows(path):
    data=path.read_bytes()
    encoding='utf-8-sig'
    for candidate in ('utf-8-sig','cp1252','latin-1'):
        try:data.decode(candidate);encoding=candidate;break
        except UnicodeDecodeError:pass
    decoded=data.decode(encoding)
    first=decoded.splitlines()[0] if decoded.splitlines() else ''
    delimiter=';' if first.count(';')>first.count(',') else ','
    reader=csv.DictReader(decoded.splitlines(),delimiter=delimiter)
    fields=[(x or '').strip().lstrip('\ufeff') for x in (reader.fieldnames or [])]
    if not fields or len(fields)<5:raise ValueError('Cabecera inválida o delimitador incorrecto')
    if len(fields)!=len(set(fields)):raise ValueError('Columnas duplicadas en cabecera')
    for row in reader:
        if None in row:raise ValueError('Fila con más columnas que la cabecera')
        if not any((v or '').strip() for v in row.values()):continue
        yield fields, {k.strip().lstrip('\ufeff'):(v or '').strip() for k,v in row.items()},encoding,delimiter

def match_month(filename):
    name=filename.lower()
    matches=re.findall(r'20(?:22|23|24|25)[-_]?(?:0[1-9]|1[0-2])',name)
    if len(matches)!=1:return None
    x=re.sub(r'\D','',matches[0]);return x[:4]+'-'+x[4:]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--descargar',action='store_true',help='Intentar descargar meses faltantes desde las fichas oficiales')
    ap.add_argument('--permitir-parcial',action='store_true',help='Generar salida incluso si faltan meses (marcada como PARCIAL)')
    args=ap.parse_args()
    RAW.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    all_files={};errors=[]
    for p in sorted(RAW.glob('*.csv')):
        mon=match_month(p.name)
        if mon not in EXPECTED_MONTHS:
            errors.append(f'Archivo ignorado: {p.name} (mes no identificable o fuera de rango)');continue
        if mon in all_files:
            errors.append(f'Duplicado para {mon}: {p.name}; conservando {all_files[mon].name}');continue
        all_files[mon]=p
    if args.descargar:
        for mon in EXPECTED_MONTHS:
            if mon in all_files:continue
            print('Descargando',mon,flush=True)
            try:
                data,url=download_month(mon)
                p=RAW / f'ReportePCBienes{mon.replace("-","")}.csv'
                p.write_bytes(data);all_files[mon]=p
                print('  OK',len(data),'bytes',url)
            except Exception as e:errors.append(str(e));print('  No disponible:',e,file=sys.stderr)
            time.sleep(0.2)
    missing=[m for m in EXPECTED_MONTHS if m not in all_files]
    if missing and not args.permitir_parcial:
        print(f'Faltan {len(missing)} meses: {", ".join(missing)}',file=sys.stderr)
        print('Agrega los CSV a datos_originales/ o usa --descargar. Para muestra: --permitir-parcial',file=sys.stderr)
        return 2
    master_fields=None;validated=[];counts=Counter();seen=set();records=[]
    for mon in EXPECTED_MONTHS:
        if mon not in all_files:continue
        p=all_files[mon];n=0;enc=None;delim=None
        try:
            for fields,row,e,d in read_rows(p):
                if master_fields is None:master_fields=fields
                if set(fields)!=set(master_fields):raise ValueError('Esquema diferente al maestro; revisar columnas')
                n+=1;enc=e;delim=d
                # conservar absolutamente todas las filas originales; detectar duplicados sin borrarlos
                ref=row.get('ORDEN_ELECTRÓNICA','')
                if ref:
                    if ref in seen:counts['referencias_repetidas']+=1
                    seen.add(ref)
                date=row.get('FECHA_FORMALIZACIÓN','')[:7]
                if date and date!=mon:counts['mes_fecha_diferente']+=1
                records.append((mon,p.name,row))
            if n==0:raise ValueError('Archivo sin registros')
            validated.append({'mes':mon,'archivo':p.name,'filas':n,'sha256':sha256(p),'encoding':enc,'separador':delim,'fuente_oficial':REFERENCES[mon]})
        except Exception as e:
            print(f'ERROR en {p.name}: {e}',file=sys.stderr)
            return 3
    if not master_fields:print('No hay CSV válidos.',file=sys.stderr);return 4
    name='ordenes_peru_compras_2022_2025_'+('PARCIAL' if missing else 'COMPLETO')+'.csv'
    target=OUT/name
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['FUENTE_MES','FUENTE_ARCHIVO']+master_fields,delimiter=';')
        writer.writeheader()
        for mon,file,row in records:
            writer.writerow({'FUENTE_MES':mon,'FUENTE_ARCHIVO':file,**row})
    manifest={'estado':'PARCIAL' if missing else 'COMPLETO','generado_utc':datetime.now(timezone.utc).isoformat(),'periodo_objetivo':'2022-01 a 2025-12','meses_esperados':48,'meses_validos':len(validated),'meses_faltantes':missing,'total_registros':len(records),'columnas_datos':master_fields,'observaciones':dict(counts),'advertencias':errors,'fuentes':validated,'salida':name,'sha256_salida':sha256(target)}
    (OUT/'manifiesto_consolidacion.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Estado: {manifest["estado"]}; meses={len(validated)}/48; filas={len(records)}; salida={target}')
    if counts:print('Advertencias estadísticas:',dict(counts))
    return 0

if __name__=='__main__':raise SystemExit(main())
