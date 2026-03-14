def retrieve(query, vectordb):

    retriever = vectordb.as_retriever(search_kwargs={"k":3})

    docs = retriever.invoke(query)

    return docs