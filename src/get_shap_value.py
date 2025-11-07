import shap
import numpy as np

def get_shap_value(model, background, inference_data) -> shap.Explanation:
    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
        model_output="raw"
    )

    prediction_value = model.predict(inference_data)[0]
    prediction_value = (np.exp(prediction_value) * 100) - 100
    shap_results = explainer(inference_data)
    return shap_results