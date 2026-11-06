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

## Things to check

- The page loads, the example data shows, and "Find blends" returns an optimal blend.
- The infeasible warning and "Find the closest blend anyway" still work.
- Time the three-solvent search with the example data and every tolerance set to 2.0.
  Outside the browser it takes about 47 s. Under Pyodide in Node it took about 103 s, so expect roughly 2x slower.
- Try it in more than one browser. Speed and memory limits differ between them.

## Known limits

- The three-solvent search blocks the page's Python worker while it runs and cannot be cancelled except by reloading.
- stlite needs internet on first load (it fetches stlite and Pyodide from a CDN).
