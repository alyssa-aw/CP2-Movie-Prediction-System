# 1. Import libraries and configure the application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json
import html
import base64
import requests
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

st.set_page_config(page_title='BoxOffice AI', page_icon='🎬', layout='wide')
BASE = Path(__file__).resolve().parent

# Apply cinema-inspired styling to the interface
st.markdown("""<style>
[data-testid="stSidebar"] {background: linear-gradient(160deg,#260910,#09090B); border-right:1px solid #59451F;}
h1,h2,h3 {color:#D4AF37 !important;}
[data-testid="stMetric"] {background:#191316; border:1px solid #59451F; border-radius:12px; padding:16px;}
[data-testid="stMetricValue"] {color:#D4AF37;}
[data-testid="stMainBlockContainer"] {max-width:1450px;}
.cinema-hero {background:radial-gradient(ellipse at top,#700D20 0%,#191316 48%,#09090B 100%); border:1px solid #D4AF37; border-radius:16px; padding:48px 28px; margin-bottom:24px; text-align:center;}
.cinema-hero p {color:#FFF4E0; letter-spacing:3px;}
.cinema-hero h1 {font-family:Georgia,serif; font-size:clamp(32px,5vw,60px);}
.poster-placeholder {background:radial-gradient(ellipse at top,#800020,#171216 75%); border:1px solid #59451F; border-radius:10px; aspect-ratio:2/3; display:flex; flex-direction:column; justify-content:center; text-align:center; padding:14px; color:#D4AF37; font-family:Georgia,serif; overflow-wrap:anywhere;}
[data-testid="stButton"] button {border-radius:9px; min-height:44px; transition:filter .15s ease;}
[data-testid="stButton"] button:hover {filter:brightness(1.2);}
</style>""", unsafe_allow_html=True)

# 2. Load the saved pipeline and exported results
@st.cache_resource
def load_model():
    return joblib.load(BASE / 'cp2_movie_box_office_model.joblib')

@st.cache_data
def read_csv(name):
    return pd.read_csv(BASE / name)

@st.cache_data
def load_metadata():
    return json.loads((BASE / 'run_metadata.json').read_text(encoding='utf-8'))

try:
    model = load_model()
    df = read_csv('modelling_ready.csv')
    best_model = load_metadata()['selected_model']
    encoder = model.named_steps['preprocessor'].named_transformers_['genre'].named_steps['encode']
    genre_options = sorted(g for g in encoder.get_feature_names_out().tolist() if g != 'unknown')
except Exception as exc:
    st.error(f'Unable to load project resources: {exc}')
    st.stop()

# 3. Validate inputs and generate a prediction
def predict_revenue(year, genres, rating, votes):
    if not all(np.isfinite([year, rating, votes])):
        raise ValueError('Inputs must be finite.')
    if not 2000 <= year <= 2024 or int(year) != year:
        raise ValueError('Select a year between 2000 and 2024.')
    if not genres or not set(genres).issubset(genre_options):
        raise ValueError('Select at least one valid genre.')
    if not 0 <= rating <= 10 or votes < 0 or int(votes) != votes:
        raise ValueError('Check rating and vote count.')
    data = pd.DataFrame([{'Year': year, 'Genres': ', '.join(genres),
                          'Rating': rating if votes > 0 else np.nan, 'Vote_Count': votes}])
    value = float(model.predict(data)[0])
    if not np.isfinite(value):
        raise ValueError('The model returned an invalid prediction.')
    return max(0.0, value)

# Create a downloadable cinema ticket using the submitted result
def ticket_png(result):
    image = Image.new('RGB', (1200, 620), '#171216')
    draw = ImageDraw.Draw(image)
    def font(size):
        try:
            return ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError:
            return ImageFont.load_default(size=size)
    draw.rounded_rectangle((24,24,1176,596), radius=28, outline='#D4AF37', width=4)
    draw.rectangle((40,40,1160,125), fill='#800020')
    draw.text((65,62), 'BOXOFFICE AI  |  ADMIT ONE', font=font(36), fill='#FFF4E0')
    draw.text((65,160), str(result['Movie Title'])[:48], font=font(38), fill='#FFF4E0')
    draw.text((65,235), 'ESTIMATED WORLDWIDE REVENUE (USD)', font=font(27), fill='#D4AF37')
    draw.text((65,290), f"${result['Estimated Worldwide Revenue (USD)']:,.0f}", font=font(65), fill='#D4AF37')
    draw.text((65,390), f"{result['Year']}  |  {result['Model']}  |  {result['Vote Count']:,} votes", font=font(26), fill='#FFF4E0')
    draw.text((65,450), 'Historical metadata estimate — not a guarantee.', font=font(24), fill='#FFF4E0')
    for i in range(80):
        x=65+i*12
        draw.rectangle((x,510,x+(5 if i%3 else 8),560),fill='#D4AF37')
    output=BytesIO()
    image.save(output,format='PNG')
    return output.getvalue()


# Optional movie posters: use a private TMDB API key if configured
@st.cache_data(ttl=86400, show_spinner=False)
def poster_url(title, year, api_key):
    if not api_key:
        return None
    try:
        response = requests.get('https://api.themoviedb.org/3/search/movie', params={'api_key':api_key,'query':title,'year':year}, timeout=5)
        response.raise_for_status()
        for movie in response.json().get('results', []):
            if movie.get('title','').casefold() == title.casefold() and movie.get('release_date','')[:4] == str(year) and movie.get('poster_path'):
                return 'https://image.tmdb.org/t/p/w342' + movie['poster_path']
    except (requests.RequestException, ValueError):
        pass
    return None

def show_movie(movie):
    title, year = str(movie['Release Group']), int(movie['Year'])
    try:
        key = st.secrets.get('TMDB_API_KEY', 'c5ae3394985dd525de4e33bcda2d541b')
    except Exception:
        key = ''
    poster = poster_url(title, year, key)
    if poster:
        st.image(poster, use_container_width=True)
    else:
        st.markdown(f'<div class="poster-placeholder">🎬<br>{html.escape(title)}<br><small>{year}</small></div>', unsafe_allow_html=True)
    st.subheader(title)
    st.caption(str(year))
    st.write(f"${movie['$Worldwide']:,.0f}")

# 4. Create navigation and reusable chart formatting
PAGES = ['Home', 'Box Office Prediction', 'Movie Explorer', 'Compare Movies', 'Movie Analytics', 'Model Performance', 'About the System']
if 'navigation' not in st.session_state:
    st.session_state.navigation = 'Home'

def navigate(destination):
    st.session_state.navigation = destination

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#09090B', plot_bgcolor='#191316', colorway=['#B91C2C','#D4AF37','#700D20','#FFF4E0','#A67C52'], font_color='#FFF4E0')
    if len(fig.data) == 1:
        trace = fig.data[0]
        if trace.type in ('bar', 'histogram', 'scatter'):
            trace.update(marker_color='#D4AF37')
        if trace.type == 'scatter' and 'lines' in (trace.mode or ''):
            trace.update(line_color='#C8102E')
    st.plotly_chart(fig, use_container_width=True, theme=None)

with st.sidebar:
    st.title('🎬 BoxOffice AI')
    st.caption('Movie Box Office Success Prediction System')
    for label, icon in zip(PAGES, ['⌂','🎟','🎞','⚔','📊','🏆','ℹ']):
        st.button(f'{icon}  {label}', key='nav_'+label, on_click=navigate, args=(label,), type='primary' if st.session_state.navigation == label else 'secondary', use_container_width=True)
    page = st.session_state.navigation
    st.divider()
    st.caption('Capstone Project 2 · Sunway University')
    st.caption('Information Systems (Data Analytics)')

# 5. Home page — cinematic introduction and navigation
if page == 'Home':
    banner = BASE / 'assets' / 'banner.jpg'
    background = ''
    if banner.exists():
        encoded = base64.b64encode(banner.read_bytes()).decode()
        background = f"background:linear-gradient(90deg,rgba(9,9,11,.85),rgba(9,9,11,.35)),url(data:image/jpeg;base64,{encoded}) center/cover;"
    st.markdown(f'<div class="cinema-hero" style="{background}"><p>★ LIGHTS. CAMERA. PREDICTION. ★</p><h1>BOXOFFICE AI</h1><h2>Every Movie Has a Story.<br>Every Story Has a Number.</h2><p>THE CINEMA EDITION</p></div>', unsafe_allow_html=True)
    a,b=st.columns(2)
    a.button('Start predicting', on_click=navigate, args=('Box Office Prediction',), type='primary', use_container_width=True)
    b.button('Explore movies', on_click=navigate, args=('Movie Explorer',), use_container_width=True)
    for col,label,value in zip(st.columns(4), ['Movie records','Years of cinema','Regression models','Selected model'], [f'{len(df):,}','25','4',best_model]):
        col.metric(label,value)
    st.header('Choose your experience')
    for col,title,description,image in zip(st.columns(3), ['Box Office Prediction','Movie Explorer','Compare Movies'], ['Create a movie scenario','Discover historical movies','Compare two scenarios'], ['prediction.jpg','explorer.jpg','analytics.jpg']):
        with col:
            with st.container(border=True):
                if (BASE/'assets'/image).exists():
                    st.image(str(BASE/'assets'/image), use_container_width=True)
                st.subheader(title)
                st.write(description)
                st.button('Explore '+title,on_click=navigate,args=(title,))
    st.header('Box office hall of fame')
    for col,(_,movie) in zip(st.columns(5),df.nlargest(5,'$Worldwide').iterrows()):
        with col:
            with st.container(border=True):
                show_movie(movie)
    st.caption('Highest recorded worldwide revenues in this dataset.')

# 6. Prediction page
elif page == 'Box Office Prediction':
    st.title('🎯 Box Office Prediction')
    st.write('Enter movie attributes to estimate worldwide revenue in USD.')
    def reset_inputs(example=False):
        st.session_state.update(p_title='Example Movie' if example else '',p_year=2024,p_genres=genre_options[:1] if example else [],p_rating=7.0,p_votes=1000)
        st.session_state.pop('prediction_result',None)
    a,b=st.columns(2)
    a.button('Try an example',on_click=reset_inputs,args=(True,))
    b.button('Reset inputs',on_click=reset_inputs)
    with st.form('prediction_form'):
        title = st.text_input('Movie title (optional)', help='Used only to label the result, not as a predictor.',key='p_title')
        a,b = st.columns(2)
        year = a.selectbox('Release year', list(range(2024,1999,-1)),key='p_year')
        genres = b.multiselect('Movie genres', genre_options, format_func=str.title,key='p_genres')
        rating = st.slider('Audience rating',0.0,10.0,7.0,0.1,key='p_rating')
        votes = st.number_input('Audience vote count',min_value=0,value=1000,step=100,key='p_votes')
        submitted = st.form_submit_button('Predict Worldwide Revenue',type='primary')
    if submitted:
        try:
            value = predict_revenue(year,genres,rating,votes)
            st.session_state['prediction_result'] = {'Movie Title':title or 'Untitled Movie','Year':year,'Genres':', '.join(genres),'Rating':rating if votes else None,'Vote Count':votes,'Estimated Worldwide Revenue (USD)':value,'Model':best_model}
            st.session_state.setdefault('history',[]).append(st.session_state['prediction_result'].copy())
        except Exception as exc:
            st.session_state.pop('prediction_result',None)
            st.error(f'Prediction unsuccessful: {exc}')
    if 'prediction_result' in st.session_state:
        result = st.session_state['prediction_result']
        st.subheader('Latest submitted prediction')
        st.markdown(f"<div class='cinema-hero'><p>🎟 BOXOFFICE AI · ADMIT ONE</p><h2>{html.escape(result['Movie Title'])}</h2><p>ESTIMATED WORLDWIDE REVENUE</p><h1>${result['Estimated Worldwide Revenue (USD)']:,.0f}</h1><p>★ ★ ★</p></div>",unsafe_allow_html=True)
        st.write('Selected model:',result['Model'])
        result_df = pd.DataFrame([result])
        st.dataframe(result_df,hide_index=True)
        st.download_button('Download prediction results',result_df.to_csv(index=False),'movie_prediction.csv','text/csv')
        st.download_button('Download cinema ticket (PNG)',ticket_png(result),'boxoffice_ticket.png','image/png')
    with st.expander('Session prediction history'):
        history=pd.DataFrame(st.session_state.get('history',[]))
        if not history.empty:
            st.dataframe(history,hide_index=True)
            st.download_button('Download history',history.to_csv(index=False),'history.csv')
        else:
            st.caption('No predictions yet.')
    st.warning('Historical metadata-based estimate, not a guaranteed pre-release forecast or profitability estimate. Ratings without votes are treated as missing.')

# 7. Movie Explorer — search and filter historical records
elif page == 'Movie Explorer':
    st.title('🎞 Discover the world of cinema')
    query=st.text_input('Search movie title')
    a,b,c=st.columns(3)
    years=a.slider('Release years',2000,2024,(2000,2024))
    selected=b.multiselect('Genres',genre_options,format_func=str.title)
    rating=c.slider('Minimum rating',0.0,10.0,0.0)
    d=df[df.Year.between(*years)].copy()
    if query: d=d[d['Release Group'].astype(str).str.contains(query,case=False,regex=False,na=False)]
    if selected:
        d=d[d.Genres.fillna('').str.lower().str.split(r'[,;|]').apply(lambda gs: bool(set(g.strip() for g in gs)&set(selected)))]
    if rating>0: d=d[d.Rating>=rating]
    minimum=st.number_input('Minimum worldwide revenue (USD)',min_value=0,value=0,step=1000000)
    d=d[d['$Worldwide']>=minimum]
    sort=st.selectbox('Sort movies by',['$Worldwide','Rating','Vote_Count','Year'])
    d=d.sort_values(sort,ascending=False)
    st.metric('Matching records',len(d))
    st.subheader('Featured results')
    for col,(_,movie) in zip(st.columns(4),d.head(4).iterrows()):
        with col:
            with st.container(border=True):
                show_movie(movie)
                st.caption(str(movie.Genres))
    st.dataframe(d[['Release Group','Year','Genres','Rating','Vote_Count','$Worldwide']],hide_index=True)
    st.download_button('Download filtered records',d.to_csv(index=False),'movies.csv')

# 8. Compare Movies — use the same trained model for two scenarios
elif page == 'Compare Movies':
    st.title('⚔ The Box Office Showdown')
    st.write('Compare two movie scenarios using the same prediction model.')
    inputs=[]
    with st.form('compare'):
        for i,col in enumerate(st.columns(2)):
            with col:
                st.subheader(f'Movie {i+1}')
                name=st.text_input('Title',f'Movie {i+1}',key=f'ct{i}')
                year=st.selectbox('Year',list(range(2024,1999,-1)),key=f'cy{i}')
                genres=st.multiselect('Genres',genre_options,format_func=str.title,key=f'cg{i}')
                rating=st.slider('Rating',0.,10.,7.,.1,key=f'cr{i}')
                votes=st.number_input('Votes',min_value=0,value=1000,key=f'cv{i}')
                inputs.append((name,year,genres,rating,votes))
        submit=st.form_submit_button('Compare predictions',type='primary')
    if submit:
        try:
            st.session_state['comparison_result']=[(name,predict_revenue(year,genres,rating,votes)) for name,year,genres,rating,votes in inputs]
        except Exception as exc:
            st.session_state.pop('comparison_result',None)
            st.error(str(exc))
    if 'comparison_result' in st.session_state:
        results=st.session_state['comparison_result']
        for col,(name,value) in zip(st.columns(2),results): col.metric(name,f'${value:,.0f}')
        st.metric('Absolute difference',f'${abs(results[0][1]-results[1][1]):,.0f}')
        comp=pd.DataFrame({'Scenario':['Movie A','Movie B'],'Title':[r[0] for r in results],'Revenue':[r[1] for r in results]})
        chart(px.bar(comp,x='Scenario',y='Revenue',color='Scenario',hover_name='Title',color_discrete_sequence=['#C8102E','#D4AF37']))
    st.caption('Scenario differences are model estimates, not causal effects or guaranteed forecasts.')

# 9. Historical movie analytics page
elif page == 'Movie Analytics':
    st.title('📊 Movie Analytics Dashboard')
    years = st.slider('Release year range',2000,2024,(2000,2024))
    d = df[df['Year'].between(*years)].copy()
    selected = st.multiselect('Filter by genre', genre_options, format_func=str.title)
    minimum_rating = st.slider('Minimum audience rating', 0.0, 10.0, 0.0)
    if selected:
        d = d[d.Genres.fillna('').str.lower().str.split(r'[,;|]').apply(lambda gs: bool(set(g.strip() for g in gs) & set(selected)))]
    if minimum_rating > 0:
        d = d[d.Rating >= minimum_rating]
    if d.empty:
        st.warning('No records match the selected years.')
        st.stop()
    a,b,c = st.columns(3)
    a.metric('Movie records',f'{len(d):,}')
    b.metric('Median revenue',f"${d['$Worldwide'].median():,.0f}")
    c.metric('Highest revenue',f"${d['$Worldwide'].max():,.0f}")
    revenue_tab, genre_tab, audience_tab = st.tabs(['Revenue Trends','Genre Analysis','Audience Behaviour'])
    with revenue_tab:
        a,b = st.columns(2)
        with a:
            chart(px.histogram(d,x='$Worldwide',nbins=40,title='Worldwide Revenue Distribution'))
        with b:
            annual = d.groupby('Year',as_index=False)['$Worldwide'].median()
            chart(px.line(annual,x='Year',y='$Worldwide',markers=True,title='Median Worldwide Revenue by Year'))
        # Separate multi-genre movies before counting genres
        g = d.assign(Genre=d['Genres'].fillna('Unknown').str.split(r'[,;|]')).explode('Genre')
        g['Genre'] = g['Genre'].str.strip().str.title()
        g = g[~g['Genre'].isin(['','Unknown'])]
        counts = g['Genre'].value_counts().head(15).rename_axis('Genre').reset_index(name='Movie Count')
        medians = g[g['Genre'].isin(counts['Genre'])].groupby('Genre',as_index=False)['$Worldwide'].median().sort_values('$Worldwide')
    with genre_tab:
        a,b = st.columns(2)
        with a:
            chart(px.bar(counts.sort_values('Movie Count'),x='Movie Count',y='Genre',orientation='h',title='Most Frequent Movie Genres'))
        with b:
            chart(px.bar(medians,x='$Worldwide',y='Genre',orientation='h',title='Median Revenue by Popular Genre'))
    with audience_tab:
        a,b = st.columns(2)
        with a:
            chart(px.scatter(d,x='Rating',y='$Worldwide',hover_name='Release Group',title='Audience Rating vs Worldwide Revenue'))
        with b:
            chart(px.scatter(d,x='Vote_Count',y='$Worldwide',hover_name='Release Group',title='Audience Vote Count vs Worldwide Revenue'))
    st.subheader('Historical Movie Records')
    search = st.text_input('Search movie title')
    if search:
        d = d[d['Release Group'].astype(str).str.contains(search,case=False,regex=False,na=False)]
    st.dataframe(d[['Release Group','Year','Genres','Rating','Vote_Count','$Worldwide']],hide_index=True)

    st.download_button('Download filtered analytics data', d.to_csv(index=False), 'analytics.csv')

# 10. Model performance page
elif page == 'Model Performance':
    st.title('🤖 Model Performance')
    st.markdown(f'<div class="cinema-hero"><p>SELECTED REGRESSION MODEL</p><h1>{html.escape(best_model)}</h1><p>Selected using grouped cross-validation</p></div>',unsafe_allow_html=True)
    test = read_csv('final_test_metrics.csv')
    baseline = read_csv('baseline_test_metrics.csv')
    comparison = read_csv('optimized_comparison.csv')
    pred = read_csv('test_predictions.csv')
    imp = read_csv('feature_importance.csv')
    exp = read_csv('feature_experiments.csv')
    st.subheader('Independent Test Set Performance — Raw Predictions')
    a,b,c = st.columns(3)
    a.metric('MAE',f"${test['MAE'].iloc[0]:,.0f}")
    b.metric('RMSE',f"${test['RMSE'].iloc[0]:,.0f}")
    c.metric('R²',f"{test['R2'].iloc[0]:.4f}")
    st.caption('MAE is average absolute error; RMSE emphasises larger errors; R² measures explained variance, not percentage accuracy.')
    st.dataframe(pd.concat([test,baseline],ignore_index=True),hide_index=True)
    base_rmse = float(baseline['RMSE'].iloc[0])
    if base_rmse > 0:
        st.metric('RMSE reduction vs median baseline', f"{100*(1-float(test['RMSE'].iloc[0])/base_rmse):.2f}%")
    with st.expander('User-facing non-negative prediction metrics'):
        st.dataframe(read_csv('display_policy_metrics.csv'),hide_index=True)
    st.subheader('Grouped Cross-Validation Comparison')
    metric = st.selectbox('Evaluation metric',['CV RMSE','CV MAE','CV R2'])
    chart(px.bar(comparison,x='Model',y=metric,color='Model',color_discrete_sequence=['#B91C2C','#D4AF37','#700D20','#FFF4E0','#A67C52'],title=f'Model Comparison: {metric}'))
    st.dataframe(comparison,hide_index=True)
    st.caption('Lower MAE and RMSE are better; higher R² is generally better. Model selection uses cross-validation, not the independent test set.')
    a,b = st.columns(2)
    with a:
        fig = px.scatter(pred,x='Actual',y='Predicted',hover_name='Movie',title='Actual vs Predicted Worldwide Revenue')
        low = min(0,pred['Actual'].min(),pred['Predicted'].min())
        high = max(pred['Actual'].max(),pred['Predicted'].max())
        fig.add_shape(type='line',x0=low,y0=low,x1=high,y1=high,line=dict(dash='dash',color='#D4AF37'))
        chart(fig)
    with b:
        chart(px.bar(imp,x='Importance',y='Feature',error_x='SD',orientation='h',title='Permutation Feature Importance'))
    chart(px.histogram(pred,x='Residual',nbins=35,title='Distribution of Prediction Residuals'))
    chart(px.bar(exp,x='Features',y='CV RMSE',title='Feature Contribution Experiment'))
    st.caption('Permutation importance indicates predictive contribution, not causality.')

# 11. About page
elif page == 'About the System':
    st.title('ℹ️ About BoxOffice AI')
    st.header('Research Aim')
    st.write('To develop a machine learning-based movie box office success prediction system using historical movie data to estimate worldwide box office revenue and support data-driven decision-making within the entertainment industry.')
    st.header('Research Objectives')
    st.markdown('1. Determine and evaluate factors influencing movie box office success.\n2. Create regression models to predict worldwide box office revenue.\n3. Compare and assess the performance of the regression models.')
    st.header('Dataset and Methodology')
    st.write(f'Enhanced Box Office Data (2000–2024), Kaggle. Processed records: {len(df):,}.')
    st.write('Predictors: release year, genres, audience rating and vote count. Four regression models and a median baseline were compared using grouped cross-validation. The selected regression model was evaluated on a held-out test set.')
    st.header('Limitations')
    st.markdown('- Historical data from 2000–2024.\n- Budget, marketing expenditure and actor popularity are not predictors.\n- Audience metadata is generally available after audience exposure.\n- Revenue is not profitability. Predictions are estimates, not guarantees.')
    st.header('How it works')
    st.write('Historical data → preprocessing → model training → grouped validation → selected model → website')
    with st.expander('Can I predict a future release?'):
        st.write('The model is limited to 2000–2024 and uses audience metadata. It is not a pre-release forecast.')
    st.header('Technologies')
    st.write('Google Colab, Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Plotly, GitHub and Streamlit.')

# 12. Display a common footer
st.divider()
st.caption('BoxOffice AI | Capstone Project 2 | Academic and research purposes')
st.caption('This product uses the TMDB API but is not endorsed or certified by TMDB. Poster availability depends on matching and API configuration.')
