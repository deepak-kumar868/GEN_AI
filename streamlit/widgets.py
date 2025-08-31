import streamlit as st
import pandas as pd

st.title("Streamlit Text Input")
name=st.text_input("Enter your name : ")

age=st.slider("Select your age",0,100,25)
st.write(f"Your age is {age}")

options=['java','python','cpp','javascript']

choice=st.selectbox("Choose you favourite language",options)
st.write(f"You Selected : {choice}")
if name:
    st.write(f"Hello, {name}")

data={
    "Name":['Deepak','Gaurav','Priti',"Neha"],
    "Age":[28,24,35,40],
    "City":["Newyork","Delhi","Patna","Bihar"]
}    

df=pd.DataFrame(data)

st.write(df)

uploded_file=st.file_uploader("Choose a csv file",type="csv")
if uploded_file:
    df=pd.read_csv(uploded_file)
    st.write(df)

