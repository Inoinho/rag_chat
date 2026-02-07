import streamlit as st
import os
import tempfile
import hashlib
from dotenv import load_dotenv

# --- LangChain Core & Messages ---
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# --- LangChain OpenAI & Vector DB ---
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# --- Document Processing ---
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter

# --- LangChain Classic ---
from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_classic.storage import LocalFileStore
from langchain_classic.embeddings import CacheBackedEmbeddings

# 코드 맨 윗부분에 추가
if not os.path.exists("./cache/"):
    os.makedirs("./cache/")
    # print("금고(cache 폴더) 생성 완료!")

load_dotenv()

st.set_page_config(page_title="화성 정복 PDF 비서", page_icon="🚀", layout="wide")
st.title("📄 PDF 실시간 학습 & 채팅")
# 1. 임베딩 결과를 저장할 로컬 창고 설정 (돈 아끼는 핵심!)
store = LocalFileStore("./cache/")
embeddings = OpenAIEmbeddings()


# 키 인코더 함수 정의
def sha256_encoder(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


# CacheBackedEmbeddings 설정 시 추가
cached_embedder = CacheBackedEmbeddings.from_bytes_store(
    embeddings,
    store,
    key_encoder=sha256_encoder,  # 이 줄을 추가하세요!
)

# --- 1. 사이드바 (설정 및 파일 업로드) ---
with st.sidebar:
    st.header("🛸 컨트롤 패널")
    # 멀티 PDF 업로드 (accept_multiple_files=True)
    uploaded_files = st.file_uploader(
        "PDF들을 올려주세요!", type="pdf", accept_multiple_files=True
    )
    if uploaded_files:
        current_file_names = [f.name for f in uploaded_files] if uploaded_files else []
        # 이전 파일 리스트와 비교 (변화가 생겼을 때만 실행)
        if "loaded_files" not in st.session_state:
            st.session_state.loaded_files = []

        # 파일 추가/삭제 감지 로직
        if set(current_file_names) != set(st.session_state.get("loaded_files", [])):
            with st.spinner("지식 창고 갱신 중..."):
                # [유령 데이터 처단] 이전 DB가 있다면 명시적으로 삭제
                # 1. DB 내부의 데이터(Collection)를 물리적으로 삭제
                if "vector_db" in st.session_state:
                    st.session_state.vector_db.delete_collection()
                    # 2. 파이썬 변수에서도 연결 끊기
                    st.session_state.vector_db = None
                all_docs = []
                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    loader = PyPDFLoader(tmp_path)
                    # 각 문서 조각에 파일 원본 이름을 메타데이터로 명시
                    for doc in loader.load():
                        doc.metadata["source_name"] = uploaded_file.name
                        all_docs.append(doc)
                    os.remove(tmp_path)

                # 2. 어떻게 쪼개졌는지 확인하기 위한 처리
                text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                split_docs = text_splitter.split_documents(all_docs)
                st.session_state.split_docs = split_docs  # 시각화용 저장

                # embeddings = OpenAIEmbeddings()
                # [지갑 사수] cached_embedder가 이미 임베딩된 문장은 캐시에서 가져옴!
                # 새로 추가된 문장만 OpenAI API를 호출함.
                vector_db = Chroma.from_documents(
                    documents=split_docs, embedding=cached_embedder
                )
                st.session_state.vector_db = vector_db
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)

                # 프롬프트 설정 (이전과 동일)
                retriever = create_history_aware_retriever(
                    llm,
                    vector_db.as_retriever(),
                    ChatPromptTemplate.from_messages(
                        [
                            ("system", "질문을 독립적인 문장으로 교정해줘."),
                            MessagesPlaceholder("chat_history"),
                            ("human", "{input}"),
                        ]
                    ),
                )

                qa_prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "제공된 문맥(context)을 사용해 답해줘.\n\n{context}",
                        ),
                        MessagesPlaceholder("chat_history"),
                        ("human", "{input}"),
                    ]
                )
                doc_chain = create_stuff_documents_chain(llm, qa_prompt)
                st.session_state.rag_chain = create_retrieval_chain(
                    retriever, doc_chain
                )
                st.session_state.loaded_files = (
                    current_file_names  # 현재 파일 리스트 저장
                )
                st.success(f"{len(uploaded_files)}개의 파일 업데이트 완료!")

    else:
        # 파일이 업로드되지 않았거나 삭제되었다면 체인 초기화
        if "rag_chain" in st.session_state:
            st.session_state.rag_chain = None
            st.session_state.split_docs = []
            st.session_state.loaded_files = []
            st.session_state.chat_history = []  # 대화 내역도 지워주는 게 깔끔하겠죠?
    # 쪼개진 문서 눈으로 확인하기 (Expander 사용)
    if "split_docs" in st.session_state:
        if len(st.session_state.split_docs) > 0:
            with st.expander("🔍 쪼개진 문서 조각 보기(max view = 10)"):
                for i, doc in enumerate(
                    st.session_state.split_docs[:10]
                ):  # 너무 많으면 5개만
                    st.write(
                        f"조각 {i+1} (출처: {doc.metadata.get('source', '알수없음')}, {doc.metadata.get('page', 0)}페이지)"
                    )
                    st.code(doc.page_content[:200] + "...")

# --- 2. 채팅 인터페이스 ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    with st.chat_message("Human" if isinstance(message, HumanMessage) else "AI"):
        st.markdown(message.content)

if prompt := st.chat_input("질문하세요!"):
    if "rag_chain" not in st.session_state:
        st.error("먼저 사이드바에서 PDF 파일을 업로드해 주세요!")
    else:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("AI"):

            def stream_data():
                # response['answer']가 한꺼번에 나오는 게 아니라 조각조각 나옵니다.
                for chunk in st.session_state.rag_chain.stream(
                    {"input": prompt, "chat_history": st.session_state.chat_history}
                ):
                    # 랭체인 1.x 버전의 retrieval_chain은 'answer' 키에 답변 조각이 담깁니다.
                    if "answer" in chunk:
                        yield chunk["answer"]

            # 스트리밍 함수를 실행하며 화면에 한 글자씩 출력!
            full_response = st.write_stream(stream_data())

            # # 1. 출처를 함께 가져오기 위해 invoke 사용 (스트리밍과 출처를 동시에 하려면 조금 더 복잡하므로 여기선 기본 응답 활용)
            # response = st.session_state.rag_chain.invoke(
            #     {"input": prompt, "chat_history": st.session_state.chat_history}
            # )
            # answer = response["answer"]
            # st.markdown(answer)

            # # 2. 출처 표시 마법
            # with st.expander("📚 답변의 근거 확인하기"):
            #     sources = set()
            #     for doc in response["context"]:
            #         source_info = f"- {doc.metadata.get('source_name', '알수없음')}  -  {doc.metadata.get('page', 0)}페이지"
            #         sources.add(source_info)
            #     for s in sources:
            #         st.write(s)

        st.session_state.chat_history.extend(
            [HumanMessage(content=prompt), AIMessage(content=full_response)]
        )
