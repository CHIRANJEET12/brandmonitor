import streamlit as st
import backend_utils as bv
import plotly.express as px

st.set_page_config(
    page_title="AI Reddit Brand Monitor",
    page_icon="🤖",
    layout="wide"
)

bv.init_db()

if 'reddit_configured' not in st.session_state:
    st.session_state['reddit_configured'] = False
if 'brand_name' not in st.session_state:
    st.session_state['brand_name'] = "OpenAI"

with st.sidebar:
    st.title("🤖 AI Reddit Monitor")
    if not st.session_state['reddit_configured']:
        st.header("Reddit API Setup")
        st.info("Please enter your Reddit API credentials to proceed.")
        client_id = st.text_input("REDDIT_CLIENT_ID")
        client_secret = st.text_input("REDDIT_CLIENT_SECRET", type="password")

        if st.button("Save & Connect"):
            if not client_id or not client_secret:
                st.warning("Please fill in both Client ID and Client Secret.")
            else:
                st.session_state['reddit_client_id'] = client_id
                st.session_state['reddit_client_secret'] = client_secret
                st.session_state['reddit_configured'] = True
                st.success("Credentials saved!")
                st.rerun()

    if st.session_state['reddit_configured']:
        st.info(f"Ollama (`{bv.MODEL}`) must be downloaded locally.")
        st.header("Configuration")
        st.session_state.brand_name = st.text_input(
            "Brand/Keyword to Monitor",
            st.session_state.brand_name
            )
        subreddits_str = st.text_area(
            "Subreddits (comma-seperated)",
            "OpenAI, ChatGPT, artificial, singularity"
        )
        subreddit_list = [s.strip() for s in subreddits_str.split(",")]

        if st.button("Fetch New Reddit Mentions"):
            with st.spinner(f"Fetching Reddit data for '{st.session_state.brand_name}'..."):
                reddit_count = bv.fetch_reddit_mention(st.session_state.brand_name,subreddit_list,st.session_state['reddit_client_id'],st.session_state['reddit_client_secret'])
                st.success(f"Added {reddit_count} new Reddit posts.")
                st.rerun()

        all_data_df = bv.get_all_mentions_as_df(st.session_state.brand_name)
        pending_df = all_data_df[all_data_df['sentiment'].isnull()]
        st.info(f"**{len(pending_df)}** New mentions")
        if not pending_df.empty:
            if st.button(f"Analyze {len(pending_df)} Pending Items"):
                progress_bar = st.progress(0,text="Analyzing mentions...")
                total = len(pending_df)

                for i, row in enumerate(pending_df.itertuples()):
                    text_to_analyze = row.text
                    sentiment = bv.get_sentiment(text_to_analyze)
                    topic = bv.get_topic(text_to_analyze)
                    urgency = bv.get_urgency(text_to_analyze)

                    if sentiment and topic and urgency:
                        bv.update_mention_analysis(row.id, sentiment, topic, urgency)

                    progress_bar.progress((i + 1) / total, text=f"Analyzing item {i + 1}/{total}")

                progress_bar.empty()
                st.success("Analysis complete!")
                st.rerun()  
    

    if st.session_state.get('reddit_configured', False): 
        st.title(f"Reddit Reputation Dashboard: {st.session_state.brand_name}")
        analyzed_df = all_data_df.dropna(subset=['sentiment']).copy()   
        tab1, tab2 = st.tabs([
            "Main Dashboard",
            "Raw Data"
        ])

        with tab1:
            st.header("Overall Brand Sentiment")
            sentiment_counts = analyzed_df['sentiment'].value_counts()
            if not sentiment_counts.empty:
                fig_pie = px.pie(
                    sentiment_counts,
                    values=sentiment_counts.values,
                    names=sentiment_counts.index,
                    title="Sentiment Breakdown",
                    color=sentiment_counts.index,
                    color_discrete_map={'Negative': 'red', 'Positive': 'green', 'Neutral': 'blue'}
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.write("No sentiment data available.")
            
            topics_exploded = analyzed_df['topic'].str.split(',').explode().str.strip()
            topic_counts = topics_exploded.value_counts()

            if not topic_counts.empty:
                fig_bar = px.bar(
                    topic_counts,
                    x=topic_counts.index,
                    y=topic_counts.values,
                    title="Top 10 Topics & Problems",
                    labels={'x': 'Topic', 'y': 'Count'}
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.write("No topics found.")


            st.divider()
            st.header("Automated Summaries")
            col_pos, col_neg, col_sug = st.columns(3)
            with col_pos:
                if st.button("Generate Positive Feedback Summary"):
                    with st.spinner("Ollama is summarizing positive feedback..."):
                        summary = bv.generate_positive_report_summary(analyzed_df) #calling the function
                        st.markdown("### Positive Summary:")
                        st.markdown(summary)

            with col_neg:
                if st.button("Generate Negative Feedback Summary"):
                    with st.spinner("Ollama is summarizing negative feedback..."):
                        summary = bv.generate_negative_report_summary(analyzed_df) #calling the function
                        st.markdown("### Negative Summary:")
                        st.markdown(summary)

            with col_sug:
                if st.button("Generate Suggestion Summary"):
                    with st.spinner("Ollama is summarizing suggestions..."):
                        summary = bv.generate_report_summary(analyzed_df) #calling the function
                        st.markdown("### Suggestion Summary:")
                        st.markdown(summary)

            with tab2:
                st.header(f"All Raw Data for '{st.session_state.brand_name}' from Reddit")
                st.dataframe(all_data_df, use_container_width=True, hide_index=True)

    else:
        st.title("Welcome to the AI Reddit Monitor")
        st.info("Please enter your Reddit API credentials in the sidebar to get started.")
