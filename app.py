import streamlit as st
import pandas as pd
import os
import time
from dotenv import load_dotenv

from sentiment_analysis import Config, PromptEngine, OpenAIClient, CostTracker, ReviewDataLoader

# Load environment variables
load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="Kiro Sentiment Analysis",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for "premium" feel
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #ff5a5f; /* Airbnb Red */
    }
    .stButton>button {
        background-color: #ff5a5f;
        color: white;
        border-radius: 5px;
        border: none;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.title("🏠 Airbnb Review Sentiment Analysis")
    st.markdown("Powered by **Kiro** and **OpenAI**")
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key Handling
        env_api_key = os.getenv("OPENAI_API_KEY")
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=env_api_key if env_api_key else "",
            help="Enter your OpenAI API key here if not set in .env"
        )
        
        if not api_key:
            st.warning("⚠️ Please provide an API key to proceed.")
            return

        model_name = st.selectbox(
            "Select Model",
            ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
            index=0
        )
        
        temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
        max_retries = st.number_input("Max Retries", 1, 5, 3)
        
        st.divider()
        st.info("💡 **Tip**: Use GPT-3.5-turbo for faster, cheaper analysis.")

    # Initialize Components
    try:
        config = Config(api_key=api_key, model_name=model_name, temperature=temperature, max_retries=max_retries)
        client = OpenAIClient(api_key=api_key, model=model_name, config=config)
        prompt_engine = PromptEngine()
        cost_tracker = CostTracker(model_name)
    except Exception as e:
        st.error(f"Failed to initialize configuration: {e}")
        return

    # Tabs
    tab1, tab2 = st.tabs(["📝 Single Review", "📊 Batch Analysis"])

    # --- TAB 1: Single Review ---
    with tab1:
        st.header("Analyze a Single Review")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            comment = st.text_area(
                "Enter Review Comment",
                height=150,
                placeholder="The apartment was clean and the host was very responsive..."
            )
            
            if st.button("Analyze Sentiment", type="primary"):
                if comment.strip():
                    with st.spinner("Analyzing..."):
                        # Build prompt and predict
                        messages = prompt_engine.build_prompt(comment)
                        result = client.predict_sentiment(comment, messages)
                        
                        # Add to cost tracker
                        cost_tracker.add_result(result)
                        
                        # Display Result
                        sentiment = result['sentiment']
                        if sentiment == 1:
                            st.success(f"### Positive (+1) 🌟")
                        elif sentiment == -1:
                            st.error(f"### Negative (-1) 😞")
                        else:
                            st.warning(f"### Neutral (0) 😐")
                        
                        st.json(result)
                else:
                    st.warning("Please enter a comment first.")

        with col2:
            st.markdown("### Cost Estimate")
            st.metric("Estimated Cost", f"${cost_tracker.get_cost():.5f}")

    # --- TAB 2: Batch Analysis ---
    with tab2:
        st.header("Batch Process from CSV")
        
        uploaded_file = st.file_uploader("Upload CSV file (must contain 'comments' column)", type=['csv'])
        
        if uploaded_file:
            loader = ReviewDataLoader()
            try:
                df = loader.load_reviews(uploaded_file, max_rows=100) # Limit for demo
                st.dataframe(df.head())
                st.caption(f"Loaded {len(df)} rows. Showing first 5.")
                
                if 'comments' not in df.columns:
                    st.error("CSV must contain a 'comments' column.")
                else:
                    if st.button("Process All Reviews"):
                        results = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        comments = loader.extract_comments(df)
                        total = len(comments)
                        
                        cost_holder = st.empty()
                        
                        for i, comment in enumerate(comments):
                            # Update status
                            status_text.text(f"Processing review {i+1}/{total}...")
                            
                            # Predict
                            messages = prompt_engine.build_prompt(comment)
                            result = client.predict_sentiment(comment, messages)
                            results.append(result)
                            
                            # Track cost
                            cost_tracker.add_result(result)
                            cost_holder.metric("Running Cost", f"${cost_tracker.get_cost():.5f}")
                            
                            # Update progress
                            progress_bar.progress((i + 1) / total)
                            
                            # Rate limit sleep
                            time.sleep(config.rate_limit_delay)
                        
                        status_text.text("Processing Complete! ✅")
                        
                        # Results DataFrame
                        results_df = pd.DataFrame(results)
                        st.dataframe(results_df)
                        
                        # Download Button
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Results CSV",
                            data=csv,
                            file_name='sentiment_analysis_results.csv',
                            mime='text/csv',
                        )
                        
                        # Visualization
                        st.subheader("Sentiment Distribution")
                        st.bar_chart(results_df['sentiment'].value_counts())
                        
            except Exception as e:
                st.error(f"Error loading file: {e}")

if __name__ == "__main__":
    main()
