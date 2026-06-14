"""
app.py
------
Streamlit web application for next-word prediction.

Run with:
    streamlit run app.py

The app loads the trained LSTM model and tokenizer from the models/ directory
and presents a simple text input.  The user types a sentence and the predicted
next word is displayed immediately.
"""

import streamlit as st
from src.predict import predict_next_word


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LSTM Next-Word Predictor",
    page_icon="🔤",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🔤 LSTM Next-Word Predictor")
st.markdown(
    """
    This app uses a **Long Short-Term Memory (LSTM)** neural network trained on
    the *Tiny Shakespeare* dataset to predict the most likely next word given
    a seed sentence.

    > **How it works:** Type a few words in the box below and the model will
    > predict what word comes next based on patterns it learned during training.
    """
)

st.divider()


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
st.subheader("Enter your seed text")
user_input = st.text_input(
    label="Seed sentence",
    placeholder="e.g.  to be or not to",
    help="Type one or more words. The model will predict the next word.",
)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if user_input.strip():
    with st.spinner("Predicting..."):
        try:
            predicted_word = predict_next_word(user_input.strip())

            st.success("Prediction complete!")
            st.markdown("### Predicted next word:")
            st.markdown(
                f"<h1 style='text-align: center; color: #4CAF50;'>{predicted_word}</h1>",
                unsafe_allow_html=True,
            )

            # Show the full sentence with the predicted word appended
            st.markdown("---")
            st.markdown("**Your input + predicted word:**")
            full_sentence = user_input.strip() + " **" + predicted_word + "**"
            st.markdown(f"> {full_sentence}")

        except FileNotFoundError as exc:
            st.error(
                f"⚠️ Model not found!\n\n"
                f"{exc}\n\n"
                f"Please open a terminal, navigate to the project folder, and run:\n"
                f"```\npython main.py\n```\n"
                f"Then refresh this page."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"An unexpected error occurred: {exc}")

else:
    st.info("👆 Enter a sentence above to get a prediction.")


# ---------------------------------------------------------------------------
# Footer / Tips
# ---------------------------------------------------------------------------
st.divider()
st.markdown(
    """
    **Tips for better predictions:**
    - Use words from Shakespeare's vocabulary (thee, thy, wherefore, …).
    - Longer seed sentences give the model more context.
    - The model predicts based on patterns in the training data, so results
      will reflect Shakespearean language style.

    *Built with TensorFlow/Keras · Streamlit · Python*
    """
)
