from pathlib import Path
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Nonparametric Models Lab",page_icon="◇",layout="wide")
st.markdown("<style>.stApp{background:#10151d;color:#f2eee2}[data-testid=stSidebar]{background:#171d27}div[data-testid=stMetric]{background:#1b222d;padding:14px;border:1px solid #363c47;border-radius:10px}</style>",unsafe_allow_html=True)
st.title("Nonparametric Models Lab")
st.caption("Explore the forest-cover training data and the feature ranges used in the lab.")
path=Path("data/forest_cover.csv")
if not path.exists(): st.error("Run this app from the repository root; expected data/forest_cover.csv."); st.stop()
df=pd.read_csv(path,nrows=30000)
numeric=df.select_dtypes(include="number").columns.tolist()
if not numeric: st.error("The sample contains no numeric columns."); st.stop()
target=st.sidebar.selectbox("Class / outcome",df.columns,index=len(df.columns)-1)
x=st.selectbox("Feature to inspect",[c for c in numeric if c!=target] or numeric)
a,b,c=st.columns(3)
a.metric("Rows in preview",f"{len(df):,}");b.metric("Columns",len(df.columns));c.metric("Missing cells",f"{int(df.isna().sum().sum()):,}")
left,right=st.columns(2)
with left:
    st.subheader("Class distribution (preview)")
    st.bar_chart(df[target].value_counts().head(20))
with right:
    st.subheader(f"{x} distribution")
    st.line_chart(df[x].dropna().reset_index(drop=True).iloc[:5000])
st.subheader("Feature summary")
st.dataframe(df[numeric].describe().T,use_container_width=True)
with st.expander("Sample rows"):
    st.dataframe(df.head(100),use_container_width=True)
st.caption("The dashboard previews the first 30,000 rows for responsiveness; use the notebook and source data for the complete lab.")
