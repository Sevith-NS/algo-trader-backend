import yfinance as yf
import pandas as pd
import numpy as np
import logging

import data_source
import news_intel

def get_ml_insights(symbol):
    try:
        df = data_source.get_history(symbol, period="2y", strict=True)
        if len(df) < 50:
            return {"error": "There isn't enough price history for these readings yet. They take 50 trading days."}

        # 1. Classic floor pivots: two supports and two resistances around the pivot
        last_day = df.iloc[-1]
        last_high = float(last_day['High'])
        last_low = float(last_day['Low'])
        last_close = float(last_day['Close'])
        
        pp = (last_high + last_low + last_close) / 3
        r1 = (pp * 2) - last_low
        s1 = (pp * 2) - last_high
        r2 = pp + (last_high - last_low)
        s2 = pp - (last_high - last_low)

        pivots = {
            "pivot": pp,
            "s1": s1,
            "r1": r1,
            "s2": s2,
            "r2": r2
        }

        # 2. Headline tone, 0 to 100: the same rating as the News tab. None when
        # there were no headlines, which isn't a neutral 50.
        try:
            fear_greed_index = news_intel.get_news_intel(symbol)["rating"]
        except Exception:
            logging.getLogger(__name__).exception("news reading failed")
            fear_greed_index = None

        return {
            "pivots": pivots,
            "current_price": last_close,
            "fear_greed_index": fear_greed_index
        }
    except data_source.HistoryFailed:
        return dict(data_source.HISTORY_FAILED)
    except Exception:
        logging.getLogger(__name__).exception("engine failure")
        return {"error": "These readings are unavailable for this symbol right now. Try again in a few minutes.", "failed": True}

def get_advanced_signals(symbol):
    try:
        df = data_source.get_history(symbol, period="1y", strict=True)
        if len(df) < 20:
            return {"error": "There isn't enough price history for these readings yet. They take 20 trading days."}

        last_close = float(df['Close'].iloc[-1])
        
        # Calculate ATR (Average True Range) for dynamic Stop Loss / Take Profit
        df['H-L'] = df['High'] - df['Low']
        df['H-PC'] = abs(df['High'] - df['Close'].shift(1))
        df['L-PC'] = abs(df['Low'] - df['Close'].shift(1))
        df['TR'] = df[['H-L', 'H-PC', 'L-PC']].max(axis=1)
        atr = df['TR'].rolling(window=14).mean().iloc[-1]
        
        # Calculate Bollinger Bands
        sma_20 = df['Close'].rolling(window=20).mean().iloc[-1]
        std_20 = df['Close'].rolling(window=20).std().iloc[-1]
        upper_bb = sma_20 + (2 * std_20)
        lower_bb = sma_20 - (2 * std_20)

        # Basic Mean-Reversion / Trend-Following Signal
        # If price is near lower BB, it's a Buy signal. If near upper BB, Sell.
        signal = "HOLD"
        action = "none"
        if last_close <= lower_bb * 1.01:
            signal = "BUY"
            action = "buy"
        elif last_close >= upper_bb * 0.99:
            signal = "SELL"
            action = "sell"
        elif last_close > sma_20:
            signal = "WEAK BUY"
            action = "buy"
        else:
            signal = "WEAK SELL"
            action = "sell"

        # Calculate TP and SL based on ATR (e.g., risk 1 ATR, reward 2 ATR)
        if "BUY" in signal:
            sl = last_close - (1.5 * atr)
            tp = last_close + (3 * atr)
        else:
            sl = last_close + (1.5 * atr)
            tp = last_close - (3 * atr)

        return {
            "symbol": symbol,
            "current_price": last_close,
            "signal": signal,
            "action": action,
            "stop_loss": sl,
            "take_profit": tp,
            "atr": atr,
            "sma_20": sma_20
        }
    except data_source.HistoryFailed:
        return dict(data_source.HISTORY_FAILED)
    except Exception:
        logging.getLogger(__name__).exception("engine failure")
        return {"error": "These readings are unavailable for this symbol right now. Try again in a few minutes.", "failed": True}

def portfolio_optimization(symbols):
    import scipy.optimize as sco  # slow to load and used only here, so a cold start skips it

    try:
        if not symbols or len(symbols) < 2:
            return {"error": "Need at least 2 symbols for optimization"}
            
        data = pd.DataFrame({s: data_source.get_close_series(s, "1y") for s in symbols}).dropna(how="all")
        if data.empty:
            return {"error": "Could not fetch data for symbols"}
            
        returns = data.pct_change().dropna()
        mean_returns = returns.mean() * 252 # Annualized
        cov_matrix = returns.cov() * 252 # Annualized
        num_assets = len(symbols)
        risk_free_rate = 0.04 # Assume 4% risk free rate for CAPM

        # Max Sharpe Ratio Optimization (Markowitz)
        def calc_portfolio_perf(weights, mean_returns, cov_matrix, risk_free_rate):
            portfolio_return = np.sum(mean_returns * weights)
            portfolio_std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return portfolio_return, portfolio_std_dev
            
        def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
            p_ret, p_std = calc_portfolio_perf(weights, mean_returns, cov_matrix, risk_free_rate)
            return -(p_ret - risk_free_rate) / p_std if p_std != 0 else 0

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.0, 1.0) for asset in range(num_assets))
        init_guess = num_assets * [1. / num_assets,]

        opt_results = sco.minimize(neg_sharpe_ratio, init_guess, args=(mean_returns, cov_matrix, risk_free_rate),
                                   method='SLSQP', bounds=bounds, constraints=constraints)

        optimal_weights = opt_results.x
        opt_ret, opt_std = calc_portfolio_perf(optimal_weights, mean_returns, cov_matrix, risk_free_rate)

        # CAPM Expected Returns
        market_data = data_source.get_close_series("^GSPC", "1y")  # S&P 500
        market_returns = market_data.pct_change().dropna()
        market_mean_return = market_returns.mean() * 252
        
        capm_returns = {}
        for idx, sym in enumerate(symbols):
            try:
                # Calculate Beta (align dates before covariance)
                aligned = pd.concat([returns[sym], market_returns], axis=1).dropna()
                cov_market = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0][1] * 252
                market_var = aligned.iloc[:, 1].var() * 252
                beta = cov_market / market_var
                
                # Expected Return = Rf + Beta * (E(Rm) - Rf)
                expected_return = risk_free_rate + beta * (market_mean_return - risk_free_rate)
                
                capm_returns[sym] = {
                    "beta": float(beta),
                    "expected_return": float(expected_return),
                    "optimal_weight": float(optimal_weights[idx])
                }
            except Exception:
                pass
                
        return {
            "portfolio_expected_annual_return": float(opt_ret),
            "portfolio_annual_volatility": float(opt_std),
            "portfolio_sharpe_ratio": float((opt_ret - risk_free_rate) / opt_std),
            "asset_details": capm_returns
        }

    except Exception:
        logging.getLogger(__name__).exception("engine failure")
        return {"error": "The forecast is unavailable for this symbol right now."}
