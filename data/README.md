# Datos

## Brazilian E-Commerce Public Dataset by Olist
- Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Descomprimir **todos los CSV** en `data/olist/`. Los que usa el proyecto:
  - `olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `olist_order_reviews_dataset.csv`
  - `olist_products_dataset.csv`, `olist_sellers_dataset.csv`, `olist_customers_dataset.csv`

## Fashion-MNIST
- Se descarga automáticamente al ejecutar `python ml/train_products.py` (torchvision) en `data/fashion_mnist/`.
- Alternativa manual: https://www.kaggle.com/datasets/zalando-research/fashionmnist

## Grocery Store Dataset (SmartRetail M3 · catalogación de frescos)
- Descargar en `data/smartretail/fuentes/` (carpeta ignorada por Git) los dos archivos del manifiesto
  `docs/smartretail/sources.json`, **con estos nombres exactos**:
  - `grocery.zip` ← https://codeload.github.com/marcusklasson/GroceryStoreDataset/zip/refs/heads/master
    (123.519.513 bytes; SHA-256 `13e7c675…74fd84`). No usar el ZIP de un commit concreto: cambia el prefijo y la huella.
  - `mobilenet_v2-7ebf99e0.pth` ← https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth (pesos iniciales).
- El entrenamiento genera `data/smartretail/frescos-v1/`, que es lo que carga el backend.
  Pasos completos en `docs/manual_instalacion.md` §4.
