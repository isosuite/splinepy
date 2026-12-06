# Viewer JavaScript

```
scene.py      splines -> scene dict {"layers": [...], "options": {...}}
   | JSON (big arrays as {"b64", "dtype"})
html.py       standalone page / screenshot (playwright)    widget.py   anywidget
   \__________________ static/viewer.bundle.js __________________/
viewer.js     renderScene(el, scene): layers -> three.js objects, UI, camera
```

- Users never need Node: `static/viewer.bundle.js` is built here and committed.
  The wheel ships the bundle, not this folder.
- Most changes belong in Python (`scene.py`, `compat.py`). Touch `viewer.js`
  only for new drawing or UI behavior.

## Build

```bash
cd splinepy/viewer/js
npm install        # once; node_modules/ is ignored
npm run build      # -> ../static/viewer.bundle.js, commit it
```

Deps are pinned exactly in `package.json` (esbuild bundles, three.js draws).
To bump: `npm install --save-dev --save-exact three@X`, build, run
`pytest tests/test_viewer.py` from the repository root, look at a screenshot,
commit all three files.
`npm audit` lists security alerts; esbuild ones matter only for `esbuild --serve`, which we never use.

## Scene contract

Each layer has `kind` and `positions` (n x 3, float32). The kinds are:

| kind | also uses | made by |
|---|---|---|
| `mesh` | `indices` (triangles), `scalars`, `texture`, color/opacity | `makeMesh` |
| `lines` | `indices` (segment pairs) | `makeLines` |
| `points` | `scalars` | `makePoints` |
| `arrows` | `vectors` | `makeArrows` |
| `labels` | `text` | HTML divs over the canvas |

A new kind needs a builder in `scene.py` and a branch in `renderScene`, where
it dispatches on `layer.kind`. `unpack` turns `{b64, dtype}` back into typed
arrays.

## Debug

Write a page with `splinepy.viewer.show(spline).save("x.html")`. Open it in a
browser, then open the devtools console (F12 / Cmd+Opt+I). Errors show up
there. `console.log(x)` is the print statement. `globalThis.splinepyViewer`
exposes `renderScene`; the handle it returns has `setScene`, `setCamera`,
`toPNG`.

## JS in one breath

Python users can pick up the rest of `viewer.js` from these:

- `const`/`let` are variables; `(a) => a * 2` is a lambda.
- `async`/`await` work like asyncio; `Promise.all` is `gather`.
- `Float32Array` is a typed 1D numpy array.
- three.js: a scene holds meshes, each a geometry plus a material, shown
  through a camera by a renderer. `TrackballControls` handles the mouse.
