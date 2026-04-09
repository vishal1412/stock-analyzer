# NSE Stock Technical Analyzer

A full-featured Indian stock analysis dashboard built with Streamlit.

## Features
- Live price, change, 52W range, volume, P/E
- EMA (5, 9, 13, 20, 21, 50, 100, 200) — selectable
- RSI (14) with overbought/oversold zones
- MACD (12, 26, 9) with histogram
- Bollinger Bands
- Support & Resistance levels
- Technical summary
- NSE and BSE support

## Deploy to Streamlit Cloud (Free — gets you a public URL)

1. **Create a GitHub account** at github.com (free)
2. **Create a new repository** — name it `stock-analyzer`
3. **Upload these 3 files** to the repo:
   - `app.py`
   - `requirements.txt`
   - `.streamlit/config.toml`
4. **Go to** [share.streamlit.io](https://share.streamlit.io)
5. **Sign in with GitHub**, click "New app"
6. Select your repo → branch: `main` → Main file: `app.py`
7. Click **Deploy** — your app will be live at:
   `https://your-username-stock-analyzer-app-xxxx.streamlit.app`

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501
