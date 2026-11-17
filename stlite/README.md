# In-browser version (stlite spike)

`index.html` runs the same `streamlit_app.py` and `blend_search.py` entirely inside the browser, using
[stlite](https://github.com/whitphx/stlite) (Streamlit on Pyodide, i.e. Python compiled to WebAssembly).
No server runs the Python and uploaded files never leave the user's machine.

## Try it locally

From the repository root:

```
python3 -m http.server 8000
```

then open <http://localhost:8000/stlite/> in Chrome, Edge, Firefox or Safari. (Opening `index.html` by
double-clicking will not work: browsers block the file downloads it needs unless it is served.)

The first load downloads Python and the packages and can take 20 to 60 seconds. Later loads use the browser cache.

## Publishing on GitHub Pages

`.github/workflows/pages.yml` publishes the app every time `main` changes. It runs `scripts/build_site.sh`, which copies
`stlite/index.html` and the files it fetches into a `_site/` folder (run it yourself to preview the exact site:
`bash scripts/build_site.sh && python3 -m http.server 8000 --directory _site`).

One-time setup, in the repository on GitHub:

1. **Settings, then Pages, then Build and deployment, then Source: GitHub Actions.**
2. Merge to `main` (or run the workflow by hand from the Actions tab). The address is shown in the workflow run and is
   `https://<user>.github.io/solvent-optimisation/`, which forwards to `stlite/`.

GitHub Pages on a free plan needs a public repository. That makes the code and the example solvent CSV public. Data a user
uploads in the app stays in their browser.

## Things to check

- The page loads, the example data shows, and "Find blends" returns an optimal blend.
- The infeasible warning and "Find the closest blend anyway" still work.
- Time the three-solvent search with the example data and every tolerance set to 2.0.
  Outside the browser it takes about 47 s. Under Pyodide in Node it took about 103 s, so expect roughly 2x slower.
- Try it in more than one browser. Speed and memory limits differ between them.

## Known limits

- The three-solvent search blocks the page's Python worker while it runs and cannot be cancelled except by reloading.
- stlite needs internet on first load (it fetches stlite and Pyodide from a CDN).
