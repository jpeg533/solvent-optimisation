# Solvent Optimiser

## Published Solvent Optimisation Scripts

The python scripts used in conjunction with the publication: DOI: XX are available in the folder PaperResources. Improvements since the release of the paper are available below and should be easier to use and don't require a local installation of Python.

## Upated Solvent Optimisation Application

Find solvent blends whose Hansen solubility parameters (δD, δP, δH) are as close as possible to a target. The maths is in [docs/theory.md](docs/theory.md).

## Use the app online

Open the app on Streamlit Community Cloud: **https://chemblend.streamlit.app/**

Nothing to install. It starts with 20 example solvents; you can upload your own CSV instead (no header row, four columns: name, δD, δP, δH).

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and git.

```
git clone https://github.com/jpeg533/solvent-optimisation.git
cd solvent-optimisation
uv run streamlit run streamlit_app.py
```

`uv` installs Python (3.12 or newer) and the dependencies on the first run. Streamlit then opens the app in your browser; if it doesn't, use the `Local URL` printed in the terminal (usually http://localhost:8501).
