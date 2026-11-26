"""Run the whole of Lab 8 (needs the Lab 7 models in lab07/results/models).

manual quantization -> dynamic/static PTQ and combinations -> ONNX -> project milestone.
"""
import manual_quant
import onnx_export
import print_versions
import project_baseline
import project_pipeline
import ptq

if __name__ == "__main__":
    print_versions.main()
    manual_quant.main()
    ptq.main()
    onnx_export.main()
    project_pipeline.main()
    project_baseline.main()
