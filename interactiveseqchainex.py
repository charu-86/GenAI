from langchain_mistralai.chat_models import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from secretapikey import API_Key

llm = ChatMistralAI(temperature=0.6, api_key=API_Key)

class BookDetail(BaseModel):
    title: str = Field(description="Name of the book")
    author: str = Field(description="Author of the book")
    reasoning: str = Field(description="Why this is a great choice")

structured_llm = llm.with_structured_output(BookDetail)

list_prompt = ChatPromptTemplate.from_template("Give me a numbered list of 5 famous books on {genre}. Just the titles and authors.")
list_chain = list_prompt | llm | StrOutputParser()

# whileloop
genre = input("What genre are you interested in? ")
book_list_text = list_chain.invoke({"genre": genre})

print("\nSuggested Books-")
print(book_list_text)

selected_book = input("\nWhich book would you like more details on?: ")

detail_prompt = ChatPromptTemplate.from_template(
    "The user chose the book: {choice}. "
    "From this original list: {context}, provide structured details about that specific book."
)
detail_chain = detail_prompt | structured_llm

result = detail_chain.invoke({"choice": selected_book, "context": book_list_text})

print("\n" + "="*30)
print(f"DETAILED VIEW: {result.title}")
print(f"AUTHOR:        {result.author}")
print(f"WHY READ IT:   {result.reasoning}")
print("="*30)