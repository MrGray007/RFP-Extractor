import os
from dotenv import load_dotenv
load_dotenv()
os.environ['HF_TOKEN']=os.getenv('HF_TOKEN')
os.environ['LANGSMITH_API_KEY']=os.getenv('LANGSMITH_API_KEY')
os.environ['LANGCHAIN_TRACKING_V2']='true'
os.environ['LANGSMITH_PROJECT']=os.getenv("LANGSMITH_PROJECT")
os.environ['GROQ_API_KEY']=os.getenv('GROQ_API_KEY')
from langchain_community.document_loaders import PDFPlumberLoader,DirectoryLoader,BSHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate,ChatPromptTemplate
# from pydantic import BaseModel,Field
# from typing import List,Dict,Optional,Union,Literal
from bs4 import BeautifulSoup
from langchain.schema import Document
from langchain_core.output_parsers import JsonOutputParser,StrOutputParser
from langchain.chains.combine_documents import create_stuff_documents_chain
import json

def text_loader_from_data(filepath='data'):
    all_docs=[]
    # file_paths=glob(os.path.join(filepath,'*'))
    for root, dirs, files in os.walk('data'):
        for file in files:
            path=f"data\{file}"
            if path.lower().endswith(('.pdf')):
                loader=PDFPlumberLoader(rf'{path}')
            elif path.lower().endswith((".html", ".htm")):
                with open(rf'{path}', 'r', encoding='utf-8') as file:
                    html_content=file.read()
                soup=BeautifulSoup(html_content, 'html.parser')
                page_text=soup.get_text(separator=' ', strip=True)
                all_docs.append(Document(page_content=page_text,metadata={"source": path}))
                #loader=BSHTMLLoader(rf'{path}')
            else:
                continue
            print(f"Loaded {path.split('.')[0]}")
            docs=loader.load()
            all_docs.extend(docs)
    return all_docs


def load_embedder():
    return HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
def build_retriver(docs):
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100)
    chunked_docs=splitter.split_documents(docs)
    embedder=load_embedder()
    library=FAISS.from_documents(docs,embedder)
    #retriver=library.as_retriever(search_type="mmr",search_kwargs={"k":k_value})
    return library

fields_details={'Bid Number': "Identify and extract all formal identification numbers for the solicitation, including 'RFP Number', 'Solicitation Number', 'PORFP Number', and any associated 'Sourcing ID' or 'eMMA Project Number'. Combine them using slashes (e.g., RFP123/Sourcing456). (Expected format: str)",
 'Title': 'Extract the full and official title of the solicitation from the documents, including any descriptive product/service name.(Expected format: str)',
 'Due Date': 'Extract the final, non-negotiable deadline (date and time) for proposal submission, ensuring any addendum-based extensions are used to provide the latest date. Specify the time zone (e.g., CST, EDT).(Expected format: str)',
 'Bid Submission Type': 'Identify the mandatory method for submitting the proposal (e.g., electronic system, manual delivery, or a specific platform name like eMMA). Also note if email or fax submissions are prohibited.(Expected format: str)',
 'Term of Bid': "Extract the total contract duration, listing the initial term and any possible renewal options in years (e.g., '3-year initial term with 2x1 year renewals for a 5-year total').(Expected format: str)",
 'Pre Bid Meeting': 'Extract the most important pre-bid communication events, such as the Pre-Proposal Meeting details (date, time, method) and the final Questions Due deadline.(Expected format: Dict[str, str])',
 'Installation': "Identify and list all mandatory post-sale setup or 'white glove' services required for the devices, including asset tagging, etching, imaging, or specific enrollment (e.g., Autopilot, Google Management).Expected format: List[str])",
 'Bid Bond Requirement': 'Determine if a formal bid bond or certificate of insurance is explicitly required to be included *with the proposal submission* or *after award*. State the requirement and deadline.(Expected format: str)',
 'Delivery Date': 'Extract the required timeframe for delivering the goods, either as a specific date or days/weeks after award/PO receipt. Note any specific stock or schedule coordination required.(Expected format: str)',
 'Payment Terms': 'Identify the primary invoice submission terms, including the required timeframe for vendor payment to subcontractors/suppliers (if present) or the payment type (e.g., fixed-price).(Expected format: str)',
 'Any Additional Documentation Required': 'List all mandatory or critical supporting documents the proposer must submit, such as affidavits (e.g., Mercury, W9), specific certifications (e.g., Reseller), or regulatory forms (e.g., Form 1295).(Expected format: List[str])',
 'MFG for Registration': 'Identify the specific manufacturer (MFG) being requested (if applicable) and confirm the required relationship the vendor must have with that MFG (e.g., Authorized Reseller, OEM-only warranty).(Expected format: str)',
 'Contract or Cooperative to use': 'Identify any underlying contract (Master Contract) the bid is released under, or if the resulting contract can be used by other entities (Cooperative/Rider Clauses).(Expected format: str)',
 'Model_no': 'For specific procurements (like the Dell laptops), extract the full model number(s). For general procurements, identify where the proposer should enter the model/make information.(Expected format: str)',
 'Part_no': 'For specific procurements, list any exact part numbers or SKUs mentioned in the specifications. For others, specify if the vendor must provide this information.(Expected format: str)',
 'Product': 'Identify all distinct categories of hardware/services being purchased (e.g., laptops, monitors, deployment) and include the required quantity/unit or the required warranty term for each category.List[dict[str,str]]',
 'contact_info': "Extract the primary contact person's name, email address, and phone number for administrative questions.(Expected format:list[ Dict[str, str]])",
 'company_name': 'Extract the full and formal name of the Issuing Organization/District.(Expected format: str)',
 'Bid Summary': 'Provide a brief summary of the procurement, stating the goal, the devices/services included, and the general duration/scope of the order.(Expected format: str)',
 'Product Specification': 'For each of the main device categories being requested, list the minimum mandatory specification for the Processor, Memory, Storage, and Warranty duration. (Expected format: List[dict[str,List[str]]])'}

 def retrieve_context(vector_db,fields_details=fields_details,k=8):
    retriver=vector_db.as_retriever(search_type="mmr",search_kwargs={"k":k})
    retrived_docs=[]
    for field,details in fields_details.items():
        context=f"{field} {details}"
        relevant_docs=retriver.get_relevant_documents(context)
        retrived_docs.extend(relevant_docs)
    final_docs=[]
    for i in retrived_docs:
        if i not in final_docs:
            final_docs.append(i)
    final_context='\n'.join([f"{d.page_content}" for d in final_docs])
    return final_context
    
def extract_RFP_data(model,context,fields_details):
    system='''
    You are an assistant that maps unstructured RFP text into the following fields. Return EXACTLY a single JSON object with keys matching these fields (use null or empty string/list when unknown).

    Extract the value for the field:
    {fields}
    from the given context about an RFP.
    '''
    user='''
    Context: (the RFP raw text is below)
    \"\"\"{text_snippet}\"\"\"

    Requirements:
    - Normalize dates to ISO format YYYY-MM-DD when possible.
    - For fields with lists, return a JSON list.

    Return only JSON format— no extra commentary.
    '''
    parser=JsonOutputParser()
    prompt=ChatPromptTemplate([('system',system),('user',user)])
    chain=prompt|model
    responde=chain.invoke({'fields':fields_details,'text_snippet':context})

    return responde

def json_format_saver(data,output_name):
    parser=JsonOutputParser()
    json_data=parser.parse(data.content)
    json_data=json.dumps(json_data,indent=4)
    if not output_name.endswith(".json"):
        output_name=f"output\{output_name}.json"
    output_name=rf'{output_name}'
    with open(output_name,'w') as f:
        f.write(json_data)
    return json_data

model='llama-3.3-70b-versatile'
llm=chat_groq=ChatGroq(model="openai/gpt-oss-20b",temperature=0)

def RFP_extractor_pipeline():
    json_output=dict()
    print(f'Data Loading started ')
    output_name='output\output.json'
    docs=text_loader_from_data(filepath='data')
    print('Loading PDF done')
    vec_db=build_retriver(docs)
    print('Vector DB built done')
    context=retrieve_context(vector_db=vec_db,k=10)
    print('Context Loaded done')
    #context[:31000] beause in chatgrok(gpt4.0) at a time 8000 token can only passed
    data=extract_RFP_data(model=llm,context=context[:31000],fields_details=fields_details)
    print('Json ready')
    json_output[output_name]=json_format_saver(data,output_name=output_name)
    print(f'{output_name} file Successfully saved')
    print("-"*30)
    print('Job done')
    return json_output
if __name__=='__main__':
    json_output=RFP_extractor_pipeline()