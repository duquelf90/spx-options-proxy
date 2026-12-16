"""
SPX Options Proxy — alimenta el GEX engine de misterevenue.com con datos reales de opciones SPX.

Corre en Render.com como servicio web independiente.
Endpoints:
  GET /spx/options  → options chain completa (0-14 DTE, hasta 10 expiraciones)
  GET /spx/spot     → solo el spot price de SPX (rápido, sin options)
  GET /health       → health check
"""
import json
import logging
import os
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("spx-proxy")

app = FastAPI(title="SPX Options Proxy", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

CACHE: dict = {}
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "15"))


def _get_spx() -> yf.Ticker:
    return yf.Ticker("SPX")


@app.on_event("startup")
def warm_cache():
    """Pre-carga el SPX ticker al arrancar para evitar cold start lento."""
    try:
        spx = _get_spx()
        _ = spx.info
        log.info("SPX ticker pre-cargado exitosamente")
    except Exception as e:
        log.warning(f"No se pudo pre-cargar SPX: {e}")


def _cache_or_fetch(key: str, ttl: int, fetcher):
    now = datetime.now().timestamp()
    if key in CACHE and (now - CACHE[key]["ts"]) < ttl:
        return CACHE[key]["data"]
    data = fetcher()
    CACHE[key] = {"data": data, "ts": now}
    return data


@app.get("/health")
def health():
    return {"status": "ok", "service": "spx-options-proxy"}


@app.get("/spx/spot")
def get_spot():
    def fetch():
        spx = _get_spx()
        info = spx.info or {}
        return {"spot": info.get("regularMarketPrice") or info.get("previousClose") or 0}

    try:
        result = _cache_or_fetch("spot", 15, fetch)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error fetching spot: {e}")
        raise HTTPException(500, f"Failed to fetch spot: {e}")


def _safe_float(v, default=None):
    if v is None:
        return default
    try:
        f = float(v)
        if pd.isna(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def _safe_int(v, default=None):
    if v is None:
        return default
    try:
        i = int(v)
        if pd.isna(i):
            return default
        return i
    except (ValueError, TypeError):
        return default


@app.get("/spx/options")
def get_options():
    def fetch():
        spx = _get_spx()
        raw_expirations = spx.options

        if not raw_expirations:
            raise ValueError("No expiration dates returned from Yahoo")

        # Limitar a 14 días, máximo 10 expiraciones
        cutoff = (datetime.now() + timedelta(days=14)).strftime("%Y-%m-%d")
        filtered = sorted([d for d in raw_expirations if d <= cutoff])[:10]

        if not filtered:
            raise ValueError("No expirations within 14 days")

        spot = None
        all_contracts = []

        # Fetch option chains en paralelo
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_map = {
                executor.submit(spx.option_chain, exp): exp for exp in filtered
            }

            for future in as_completed(future_map):
                exp = future_map[future]
                try:
                    chain = future.result()
                except Exception as e:
                    log.warning(f"Error fetching {exp}: {e}")
                    continue

                # Extraer spot del primer registro disponible
                if spot is None:
                    for _, row in chain.calls.iterrows():
                        spot = _safe_float(row.get("currentPrice")) or spot
                        if spot:
                            break

                for _, row in chain.calls.iterrows():
                    strike = _safe_float(row.get("strike"))
                    if not strike or strike <= 0:
                        continue
                    all_contracts.append({
                        "strike": strike,
                        "type": "call",
                        "expiry": exp,
                        "bid": _safe_float(row.get("bid")),
                        "ask": _safe_float(row.get("ask")),
                        "iv": _safe_float(row.get("impliedVolatility")),
                        "openInterest": _safe_int(row.get("openInterest")),
                    })

                for _, row in chain.puts.iterrows():
                    strike = _safe_float(row.get("strike"))
                    if not strike or strike <= 0:
                        continue
                    all_contracts.append({
                        "strike": strike,
                        "type": "put",
                        "expiry": exp,
                        "bid": _safe_float(row.get("bid")),
                        "ask": _safe_float(row.get("ask")),
                        "iv": _safe_float(row.get("impliedVolatility")),
                        "openInterest": _safe_int(row.get("openInterest")),
                    })

        return {
            "spot": spot or 0,
            "availableExpirations": filtered,
            "contracts": all_contracts,
        }

    try:
        result = _cache_or_fetch("options", CACHE_TTL_S, fetch)
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(500, f"Failed to fetch options: {e}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8241"))
    uvicorn.run(app, host="0.0.0.0", port=port)