import streamlit as st
import pandas as pd
import numpy as np


st.title("Hello strealit")

st.write("This is simple text")

df=pd.DataFrame({'first_column':[1,2,3,4,5],'second_column':[10,20,30,40,50]})

st.write("Here is dataframe")
st.write(df)


chart_data=pd.DataFrame(
    np.random.randn(20,3),columns=['a','b','c']
)
# create a line chart
st.line_chart(chart_data)