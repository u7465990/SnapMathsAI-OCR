# First convert Paddle to ONNX
import paddle2onnx
paddle2onnx.command.c_paddle_to_onnx(
    model_dir="your_paddle_model",
    save_file="model.onnx"
)

# Then ONNX to CoreML
import coremltools as ct
model = ct.converters.onnx.convert(
    model='model.onnx',
    minimum_ios_deployment_target='13'
)
model.save('PaddleOCR_RNJ.mlmodel')