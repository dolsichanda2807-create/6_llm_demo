# 6_llm_demo
from langchain_groq import ChatGroq
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGroq(groq_api_key="API KEY",
                     model="openai/gpt-oss-120b")


title_prompt = PromptTemplate(
    input_variables=["topic"],
    template="""You are an experienced speech writer.
   You need to craft an impactful title for a speech 
   on the following topic: {topic}
   Answer exactly with one title.	
   """
)
speech_prompt = PromptTemplate(
    input_variables=["title"],
    template="""You need to write a powerful speech of 350 words
     for the following title: {title}
     include the title in the speech output.
    """
)

first_chain = title_prompt | llm | StrOutputParser()
second_chain = speech_prompt | llm | StrOutputParser()
final_chain = first_chain | second_chain

st.title("Speech generator")
topic = st.text_input("Enter the Topic:")
if topic:

    response = final_chain.invoke({"topic": topic})
    st.write(response)
