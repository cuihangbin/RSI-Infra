# Project media

The Pages site is static. Run `python3 -m http.server 8000 --directory site` from the repository root to preview it. The site has no frontend build step.

- `node scripts/brand.mjs` redraws the SVG mark, loop and README banner using one parametric knot.
- `python3 scripts/trajectory.py runs/cpu` exports a timing-free excerpt from a successful two-round native run with local staging. Review the excerpt before publishing. The last rollback command illustrates how to restore a release.
- `node scripts/demo.cjs` uses [sharp](https://sharp.pixelplumbing.com/) 0.34+ to render the replay as a 31.5-second GIF. Install sharp in a temporary directory and point NODE_PATH at its node_modules. The checked-in media are ready to use.
