"""
Streamlit Frontend Application

Provides a user interface for:
- Image upload
- Disease prediction
- Model selection
- Results visualization
"""

import sys
import streamlit as st
import numpy as np
from pathlib import Path
from PIL import Image
from io import BytesIO
import tempfile
import pyspark

# Ensure `src` imports work when launched via `streamlit run src/frontend/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import Config
from src.utils.logger import get_logger
from src.utils.image_processor import ImageProcessor
from src.utils.spark_manager import SparkManager
from pyspark.ml import PipelineModel


logger = get_logger("StreamlitApp")


def get_environment_compatibility_message() -> str | None:
    """Return compatibility warning for known unsupported Spark/Python combos.
    
    Compatible environments:
    - PySpark 3.4+ with Python 3.10+
    - PySpark 4.0+ with Python 3.12+
    """
    py = sys.version_info
    spark_version = pyspark.__version__

    # Only flag PySpark 3.3.x with Python 3.12+ as incompatible
    if spark_version.startswith("3.3") and py.major == 3 and py.minor >= 12:
        return (
            f"Incompatible environment: Python {py.major}.{py.minor} + "
            f"PySpark {spark_version}.\n"
            "Upgrade PySpark to 3.4+ to resolve this."
        )

    # All other combinations are compatible
    return None


class PredictionApp:
    """Streamlit application for disease prediction."""

    def __init__(self):
        """Initialize the Streamlit app."""
        self.logger = get_logger("StreamlitApp")
        self.loaded_models = {}

    def load_model(self, model_path: str):
        """
        Load a trained Spark MLlib model (handles both Pipeline and classifier models).

        Args:
            model_path (str): Path to saved model.

        Returns:
            PipelineModel, RandomForestClassifier, or LogisticRegression: Loaded model.
        """
        if model_path not in self.loaded_models:
            try:
                from pyspark.ml.classification import RandomForestClassificationModel, LogisticRegressionModel
                
                spark = SparkManager.get_session()
                
                # Try loading as PipelineModel first
                try:
                    model = PipelineModel.load(model_path)
                    self.loaded_models[model_path] = model
                    logger.info(f"Loaded model as PipelineModel from {model_path}")
                except:
                    # Try RF classifier
                    try:
                        model = RandomForestClassificationModel.load(model_path)
                        self.loaded_models[model_path] = model
                        logger.info(f"Loaded model as RandomForestClassifier from {model_path}")
                    except:
                        # Try LR classifier
                        model = LogisticRegressionModel.load(model_path)
                        self.loaded_models[model_path] = model
                        logger.info(f"Loaded model as LogisticRegression from {model_path}")
                        
            except Exception as e:
                logger.error(f"Failed to load model: {str(e)}")
                raise RuntimeError(f"Unable to load model from {model_path}: {str(e)}") from e

        return self.loaded_models[model_path]

    def preprocess_image(self, image_file) -> np.ndarray:
        """
        Preprocess uploaded image.

        Args:
            image_file: Uploaded image file.

        Returns:
            np.ndarray: Preprocessed feature vector.
        """
        try:
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(image_file.getbuffer())
                tmp_path = tmp.name

            # Process image
            features = ImageProcessor.process_image(tmp_path)

            # Clean up
            Path(tmp_path).unlink()

            return features

        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            raise

    def display_header(self):
        """Display application header."""
        st.set_page_config(
            page_title="Plant Disease Detection",
            page_icon="",
            layout="wide",
        )

        st.markdown("---")
        st.title(" Plant Disease Detection")
        st.subheader("Distributed ML Classification using Apache Spark MLlib")
        st.markdown("---")

    def display_sidebar(self):
        """Display sidebar options."""
        st.sidebar.title("Configuration")

        st.sidebar.info(
            "This application uses Spark MLlib models "
            "to classify plant diseases from leaf images."
        )

        st.sidebar.markdown("### Dataset Information")
        st.sidebar.write(
            f"- Image Size: {Config.IMAGE_SIZE}x{Config.IMAGE_SIZE}"
        )
        st.sidebar.write(
            f"- Feature Vector Size: {Config.FEATURE_VECTOR_SIZE}"
        )
        st.sidebar.write(
            f"- Models Trained: Logistic Regression, Random Forest"
        )

    def display_upload_section(self):
        """Display image upload section."""
        st.header(" Upload Plant Leaf Image")

        col1, col2 = st.columns([2, 1])

        with col1:
            uploaded_file = st.file_uploader(
                "Choose an image file (JPG, PNG)",
                type=["jpg", "jpeg", "png"],
                help="Upload a clear image of a plant leaf",
            )

        with col2:
            st.markdown("")
            st.markdown("")
            use_example = st.checkbox("Use example image")

        return uploaded_file, use_example

    def display_image_preview(self, image_file):
        """Display preview of uploaded image."""
        st.header(" Image Preview")

        image = Image.open(image_file)
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            st.image(image, width="stretch")

        # Display image info
        with col1:
            st.write(f"**Dimensions:** {image.size}")
            st.write(f"**Format:** {image.format}")

        with col3:
            st.write(f"**Mode:** {image.mode}")

    def select_model(self):
        """Display model selection."""
        st.header(" Select Model")

        model_options = {
            "Logistic Regression": "logistic_regression",
            "Random Forest": "random_forest",
        }

        selected_model = st.selectbox(
            "Choose a trained model for prediction",
            options=list(model_options.keys()),
            help="Select the model you want to use for prediction",
        )

        return model_options[selected_model]

    def make_prediction(self, model, features: np.ndarray) -> dict:
        """
        Make prediction using the model.

        Args:
            model: Trained model.
            features (np.ndarray): Feature vector.

        Returns:
            dict: Prediction result.
        """
        try:
            spark = SparkManager.get_session()

            # Ensure features is correct shape  
            if features is None or len(features) != Config.FEATURE_VECTOR_SIZE:
                raise ValueError(
                    f"Invalid feature vector size: {len(features) if features is not None else 0} "
                    f"(expected {Config.FEATURE_VECTOR_SIZE})"
                )

            # Build a single-row DataFrame using SQL literals only.
            # This avoids Python-object serialization issues with PySpark 3.3 + Python 3.12.
            from pyspark.sql import functions as F
            from pyspark.ml.functions import array_to_vector

            feature_array_col = F.array(*[F.lit(float(x)) for x in features.tolist()])
            prediction_data = spark.range(1).select(
                array_to_vector(feature_array_col).alias("features")
            )

            # Make prediction
            result = model.transform(prediction_data).collect()

            if result:
                prediction = int(result[0].prediction)
                probability = result[0].probability

                return {
                    "prediction": prediction,
                    "probability": probability,
                    "success": True,
                }
            else:
                return {
                    "success": False,
                    "error": "No prediction result",
                }

        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return {
                "success": False,
                "error": str(e),
            }

    def display_results(self, result: dict):
        """Display prediction results."""
        st.header(" Prediction Results")

        if result["success"]:
            col1, col2 = st.columns([1, 1])

            with col1:
                st.metric("Prediction", f"Class {int(result['prediction'])}")

            with col2:
                if result["probability"]:
                    max_prob = float(max(result["probability"]))
                    st.metric("Confidence", f"{max_prob * 100:.2f}%")

            # Display probabilities
            st.write("### Prediction Probabilities")
            if result["probability"]:
                probs = result["probability"]
                for i, prob in enumerate(probs):
                    st.progress(float(prob), text=f"Class {i}: {float(prob)*100:.2f}%")

        else:
            st.error(f" Prediction Failed: {result.get('error', 'Unknown error')}")

    def run(self):
        """Run the Streamlit application."""
        try:
            # Display UI
            self.display_header()
            self.display_sidebar()

            compatibility_msg = get_environment_compatibility_message()
            if compatibility_msg is not None:
                st.error(compatibility_msg)
                st.info("Frontend UI is running, but Spark model inference is disabled in this environment.")
                return

            # Check for saved models
            model_dir = Config.MODELS_DIR
            available_models = list(model_dir.glob("*"))

            if not available_models:
                st.warning(
                    " No trained models found. "
                    "Please run the training pipeline first."
                )
                st.info(
                    "Run: `python scripts/run_pipeline.py` to train models"
                )
                return

            # File upload
            uploaded_file, use_example = self.display_upload_section()

            if uploaded_file is not None:
                # Display preview
                self.display_image_preview(uploaded_file)

                st.markdown("---")

                # Model selection
                model_name = self.select_model()

                # Make prediction button
                if st.button(" Make Prediction", use_container_width=True):
                    with st.spinner("Processing image and making prediction..."):
                        try:
                            # Preprocess image
                            features = self.preprocess_image(uploaded_file)

                            if features is None:
                                st.error("Failed to process image")
                                return

                            # Load model
                            latest_model_path = None
                            for model_path in sorted(available_models):
                                if model_name in model_path.name:
                                    latest_model_path = str(model_path)
                                    break

                            if latest_model_path is None:
                                st.error(f"Model '{model_name}' not found")
                                return

                            # Load and predict
                            model = self.load_model(latest_model_path)
                            result = self.make_prediction(model, features)

                            # Display results
                            self.display_results(result)

                        except Exception as e:
                            st.error(f"Error during prediction: {str(e)}")
                            logger.error(f"Prediction error: {str(e)}")

            else:
                st.info(" Upload an image to get started")

            # Footer
            st.markdown("---")
            st.success(
                "Distributed Plant Disease Detection System powered by Apache Spark MLlib"
            )

        except Exception as e:
            st.error(f"Application error: {str(e)}")
            logger.error(f"App error: {str(e)}")


if __name__ == "__main__":
    app = PredictionApp()
    app.run()
