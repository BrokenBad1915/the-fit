# The Fit

Ronit Mehta's portfolio, live at https://ronit-mehta.vercel.app. The page opens as static. Each internship, project and failure is one observation, and clicking
it adds that observation to a Gaussian process, so the static settles into a curve. Past today there is no data, so the
curve opens into a forecast.

The hurricane page runs a trained YOLOv8n model in the visitor's browser. Nothing is sent to a server.

## Run it

Needs Node 22 or newer.

```sh
npm install
npm run dev      # http://localhost:4321
npm test
npm run check
npm run build    # writes the static site to dist/
```

## Where things are

- `src/content/entries/`: one file per point on the timeline
- `src/content/log/`: the learning log. Copy `_template.md`, drop the underscore and write
- `src/lib/gp.ts`: the Gaussian process
- `src/scripts/field.ts`: the particles (WebGL, using OGL)
- `src/pages/work/`: the hands-on pages
- `src/workers/detect.ts`: the in-browser damage detector

## Licences

- Code and the trained model in `public/model/`: [AGPL-3.0](LICENSE). The model was trained with
  [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- Satellite tiles in `src/assets/tiles/`: [Maxar Open Data Program](https://registry.opendata.aws/maxar-open-data/),
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), cut into tiles. They are not covered by the AGPL.
- The written content is Ronit Mehta's own.
