import requests
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')

def buscar_livros(query, max_results=20):
    url = f"https://www.googleapis.com/books/v1/volumes?q={query}&maxResults={max_results}"
    response = requests.get(url)
    data = response.json()
    livros = []
    for item in data.get('items', []):
        info = item.get('volumeInfo', {})
        descricao = info.get('description', '') or ''
        categorias = ', '.join(info.get('categories', []))
        texto = f"{info.get('title', '')} {categorias} {descricao}"
        livros.append({
            'id': item.get('id', ''),
            'titulo': info.get('title', ''),
            'autores': info.get('authors', []),
            'categorias': info.get('categories', []),
            'descricao': descricao,
            'texto': texto
        })
    return livros

def recomendar_livros(livro_base, lista_livros, top_n=5):
    textos = [livro['texto'] for livro in lista_livros]
    stop_words_pt = stopwords.words('portuguese')
    vectorizer = TfidfVectorizer(stop_words=stop_words_pt)
    tfidf_matrix = vectorizer.fit_transform(textos)
    
    idx_base = None
    for i, livro in enumerate(lista_livros):
        if livro['id'] == livro_base['id']:
            idx_base = i
            break
    if idx_base is None:
        print("Livro base não encontrado na lista.")
        return []
    
    cosine_sim = cosine_similarity(tfidf_matrix[idx_base], tfidf_matrix).flatten()
    similares_idx = cosine_sim.argsort()[::-1]
    similares_idx = [i for i in similares_idx if i != idx_base]
    
    recomendados = []
    for i in similares_idx[:top_n]:
        recomendados.append((lista_livros[i], cosine_sim[i]))
    return recomendados

def main():
    titulo_base = input("Digite o título do livro base para recomendação: ").strip()
    if not titulo_base:
        print("Título vazio. Encerrando.")
        return
    
    livros_base = buscar_livros(titulo_base, max_results=5)
    if not livros_base:
        print("Livro base não encontrado.")
        return
    livro_base = livros_base[0]
    print(f"\nLivro base escolhido: {livro_base['titulo']} - Categorias: {livro_base.get('categorias', [])}")
    
    if livro_base.get('categorias'):
        genero = livro_base['categorias'][0]
    else:
        genero = input("Não foi possível identificar o gênero. Digite um gênero para buscar recomendações: ").strip()
        if not genero:
            print("Gênero vazio. Encerrando.")
            return
    
    lista_livros = buscar_livros(genero, max_results=30)
    
    if all(l['id'] != livro_base['id'] for l in lista_livros):
        lista_livros.append(livro_base)
    
    if not lista_livros:
        print("Nenhum livro encontrado para o gênero informado.")
        return
    
    recomendados = recomendar_livros(livro_base, lista_livros, top_n=5)
    
    print("\nLivros recomendados similares:")
    for livro, _ in recomendados:
        autores = ', '.join(livro.get('autores', [])) if livro.get('autores') else 'Autor desconhecido'
        categorias = ', '.join(livro.get('categorias', [])) if livro.get('categorias') else 'Sem categoria'
        print(f"- {livro['titulo']}")
        print(f"  Autores: {autores}")
        print(f"  Categorias: {categorias}\n")

if __name__ == "__main__":
    main()
