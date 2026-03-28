from langchain_core.documents import Document
import pandas as pd 


def dataconverter():
  df = pd.read_csv("C:\\Users\\shubh\\OneDrive\\Desktop\\Project\\data\\flipkart_product_review.csv")
  
  df = df[['product_title','summary','review']]
  
  product_list = []
  
  for index, row in df.iterrows():
        obj = {
                'product_name': row['product_title'],
                'review': row['review'],
                'summary': row['summary']
            }
    
        product_list.append(obj)
        
  docs = []
  
  for entry in product_list:
    metadata = {"product_name":entry['product_name'],"summary":entry['summary']}
    doc = Document(page_content=entry['review'],metadata=metadata)
    docs.append(doc)
    
  return docs