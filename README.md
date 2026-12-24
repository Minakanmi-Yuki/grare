# GraRe project website

Project website for the AAAI 2027 paper **GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors**.

- Website: https://minakanmi-yuki.github.io/GraRe/
- Paper and supplementary material: https://arxiv.org/abs/2608.00946
- Research code: https://github.com/Minakanmi-Yuki/GraRe

This `gh-pages` branch contains only the published static website. GitHub Pages serves its root directory directly; `.nojekyll` disables Jekyll processing. Run `python3 pack.py` after editing styles.css, cases.js or assets/overview-lite.js to refresh the inline copies in index.html. No dependencies are required.

Edit `index.html`, `styles.css`, `app.js`, and the referenced files in `assets/` to update the page. Relative asset paths support deployment under `/GraRe/`.

The arXiv, GitHub, and Hugging Face brand icons come from [Simple Icons](https://github.com/simple-icons/simple-icons) under CC0-1.0; see [LICENSE-simple-icons.md](LICENSE-simple-icons.md).
