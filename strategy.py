import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover


# ==================================================
# 1. LOAD & PREPARE DATA
# ==================================================

DATA_PATH = "data/XAUUSD.csv"

# HistData CSV format:
# Date, Time, Open, High, Low, Close, Volume
df = pd.read_csv(DATA_PATH)

df.columns = ["Date", "Time", "Open", "High", "Low", "Close", "Volume"]

# Combine Date + Time → Datetime index
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%Y.%m.%d %H:%M"
)

df.set_index("Datetime", inplace=True)
df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)

# Ensure proper ordering
df.sort_index(inplace=True)

print("✅ Data loaded correctly")
print(df.head())
print("Rows:", len(df))


# ==================================================
# 2. STRATEGY (TREND + VOLATILITY FILTER)
# ==================================================

class TrendVolatilityStrategy(Strategy):
    fast_ma = 20
    slow_ma = 100
    atr_period = 14
    atr_multiplier = 2.0
    atr_min = 0.5   # volatility filter (tunable)

    def init(self):
        close = self.data.Close

        # Moving averages
        self.fast = self.I(
            lambda x: pd.Series(x).rolling(self.fast_ma).mean(),
            close
        )
        self.slow = self.I(
            lambda x: pd.Series(x).rolling(self.slow_ma).mean(),
            close
        )

        # ATR (implemented safely for backtesting.py)
        def atr(high, low, close):
            high = pd.Series(high)
            low = pd.Series(low)
            close = pd.Series(close)

            tr = pd.concat([
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            ], axis=1).max(axis=1)

            return tr.rolling(self.atr_period).mean()

        self.atr = self.I(
            atr,
            self.data.High,
            self.data.Low,
            close
        )

    def next(self):
        # Skip until indicators are ready
        if pd.isna(self.atr[-1]) or pd.isna(self.slow[-1]):
            return

        # Volatility filter
        if self.atr[-1] < self.atr_min:
            return

        price = self.data.Close[-1]

        # ENTRY
        if not self.position:
            if self.fast[-1] > self.slow[-1]:
                self.buy(sl=price - self.atr_multiplier * self.atr[-1])
            elif self.fast[-1] < self.slow[-1]:
                self.sell(sl=price + self.atr_multiplier * self.atr[-1])

        # EXIT on trend reversal
        else:
            if self.position.is_long and self.fast[-1] < self.slow[-1]:
                self.position.close()
            elif self.position.is_short and self.fast[-1] > self.slow[-1]:
                self.position.close()


# ==================================================
# 3. BACKTEST
# ==================================================

bt = Backtest(
    df,
    TrendVolatilityStrategy,
    cash=100_000,
    commission=0.00002,     # competition rule
    trade_on_close=True
)

stats = bt.run()

print("\n📊 BACKTEST RESULTS")
print(stats)

# bt.plot()   # optional
