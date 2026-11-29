import { lazy, Suspense } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { LoadingState } from "./components/common";
import Layout from "./components/Layout";
import Dashboard from "./pages/Dashboard";
import Delay from "./pages/Delay";
import Demand from "./pages/Demand";
import Products from "./pages/Products";
import Sellers from "./pages/Sellers";
import Reviews from "./pages/Reviews";
import PeruMontos from "./pages/PeruMontos";

const Market = lazy(() => import("./pages/smartretail/Market"));
const Documents = lazy(() => import("./pages/smartretail/Documents"));
const SalesReference = lazy(() => import("./pages/smartretail/SalesReference"));
const Profiles = lazy(() => import("./pages/smartretail/Profiles"));
const FreshProducts = lazy(() => import("./pages/smartretail/FreshProducts"));

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="retrasos" element={<Delay />} />
        <Route path="peru/montos" element={<PeruMontos />} />
        <Route path="demanda" element={<Demand />} />
        <Route path="productos" element={<Products />} />
        <Route path="vendedores" element={<Sellers />} />
        <Route path="resenas" element={<Reviews />} />
        <Route path="smartretail" element={<Navigate to="/smartretail/mercado" replace />} />
        <Route path="smartretail/mercado" element={<Suspense fallback={<LoadingState />}><Market /></Suspense>} />
        <Route path="smartretail/documentos" element={<Suspense fallback={<LoadingState />}><Documents /></Suspense>} />
        <Route path="smartretail/estimacion" element={<Suspense fallback={<LoadingState />}><SalesReference /></Suspense>} />
        <Route path="smartretail/perfiles" element={<Suspense fallback={<LoadingState />}><Profiles /></Suspense>} />
        <Route path="smartretail/catalogacion" element={<Suspense fallback={<LoadingState />}><FreshProducts /></Suspense>} />
      </Route>
    </Routes>
  );
}
