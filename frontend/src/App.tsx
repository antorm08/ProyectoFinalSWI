import { lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
const Dashboard = lazy(() => import("./pages/Dashboard"));
const Delay = lazy(() => import("./pages/Delay"));
const Demand = lazy(() => import("./pages/Demand"));
const Products = lazy(() => import("./pages/Products"));
const Sellers = lazy(() => import("./pages/Sellers"));
const Reviews = lazy(() => import("./pages/Reviews"));
const PeruMontos = lazy(() => import("./pages/PeruMontos"));

const Home = lazy(() => import("./pages/smartretail/Home"));
const Market = lazy(() => import("./pages/smartretail/Market"));
const Documents = lazy(() => import("./pages/smartretail/Documents"));
const SalesReference = lazy(() => import("./pages/smartretail/SalesReference"));
const Profiles = lazy(() => import("./pages/smartretail/Profiles"));
const FreshProducts = lazy(() => import("./pages/smartretail/FreshProducts"));

export default function App() {
  return (
    <Routes>
      <Route element={<Layout historical />}>
        <Route path="commerceai" element={<Dashboard />} />
        <Route path="retrasos" element={<Delay />} />
        <Route path="peru/montos" element={<PeruMontos />} />
        <Route path="demanda" element={<Demand />} />
        <Route path="productos" element={<Products />} />
        <Route path="vendedores" element={<Sellers />} />
        <Route path="resenas" element={<Reviews />} />
      </Route>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="smartretail" element={<Navigate to="/" replace />} />
        <Route path="smartretail/mercado" element={<Market />} />
        <Route path="smartretail/documentos" element={<Documents />} />
        <Route path="smartretail/estimacion" element={<SalesReference />} />
        <Route path="smartretail/perfiles" element={<Profiles />} />
        <Route path="smartretail/catalogacion" element={<FreshProducts />} />
      </Route>
    </Routes>
  );
}
