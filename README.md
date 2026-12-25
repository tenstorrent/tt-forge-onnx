# Quasar model bring-up report - figures and workbook

This branch carries **only** report artifacts. It holds no source, is part of no pull
request, and changes nothing in `main`. It exists because a GitHub pull-request comment can
only display an image from a URL, and this is the URL.

* `Quasar_model_bringup_report_20261225.xlsx` - every layer of all eight models: op,
  attributes, input/output shapes and dtypes, whether it ran on Quasar or on the host CPU,
  and for every host layer, why.
* `figures/` - for each model, the CPU golden result beside the Quasar result.

The numbers were measured on the Quasar functional simulator (ttsim rc0916), one ONNX node
per segment, every model output scored against an ONNX Runtime fp32 CPU golden. The
workbook's "Build and provenance" sheet pins the four repository versions they came from,
and its "Legend and method" sheet says how to reproduce them.

Delete this branch when the pull requests that link it are closed.
