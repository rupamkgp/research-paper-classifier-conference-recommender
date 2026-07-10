import os
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import pandas as pd
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

def fetch_arxiv_papers(query, max_results=250):
    url = f"http://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}&max_results={max_results}"
    try:
        with urllib.request.urlopen(url) as response:
            xml_data = response.read()
        root = ET.fromstring(xml_data)
        
        papers = []
        ns = {'atom': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}
        
        for entry in root.findall('atom:entry', ns):
            title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
            abstract = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
            
            authors = []
            for author in entry.findall('atom:author', ns):
                name = author.find('atom:name', ns).text
                if name:
                    authors.append(name.strip())
            authors_str = ", ".join(authors)
            
            categories = []
            for category in entry.findall('atom:category', ns):
                term = category.attrib.get('term')
                if term:
                    categories.append(term)
            categories_str = ", ".join(categories)
            
            papers.append({
                'title': title,
                'abstract': abstract,
                'authors': authors_str,
                'categories': categories_str
            })
        return papers
    except Exception as e:
        print(f"Error fetching query {query}: {e}")
        return []

def assign_conferences(papers):
    labeled_papers = []
    counts = {conf: 0 for conf in ["CVPR", "NeurIPS", "ICML", "ICLR", "ACL", "EMNLP", "KDD", "AAAI", "IJCAI"]}
    
    for paper in papers:
        title_lower = paper['title'].lower()
        abstract_lower = paper['abstract'].lower()
        cats = paper['categories'].lower()
        
        assigned = None
        
        if "cs.cv" in cats:
            assigned = "CVPR"
        elif "cs.cl" in cats:
            if any(w in title_lower or w in abstract_lower for w in ["empirical", "sentiment", "corpus", "corpora", "nlp"]):
                assigned = "EMNLP"
            else:
                assigned = "ACL"
        elif "cs.db" in cats or "cs.ir" in cats or "datamining" in title_lower or "data mining" in abstract_lower:
            assigned = "KDD"
        elif "cs.lg" in cats or "stat.ml" in cats:
            if any(w in title_lower or w in abstract_lower for w in ["representation", "adversarial", "contrastive", "self-supervised"]):
                assigned = "ICLR"
            elif any(w in title_lower or w in abstract_lower for w in ["reinforcement", "bandit", "optimization", "gradient", "convergence"]):
                assigned = "ICML"
            else:
                assigned = "NeurIPS"
        elif "cs.ai" in cats:
            if hash(paper['title']) % 2 == 0:
                assigned = "AAAI"
            else:
                assigned = "IJCAI"
        else:
            if any(w in title_lower or w in abstract_lower for w in ["image", "object detection", "segmentation", "vision"]):
                assigned = "CVPR"
            elif any(w in title_lower or w in abstract_lower for w in ["translation", "language model", "linguistic", "text"]):
                assigned = "ACL"
            elif any(w in title_lower or w in abstract_lower for w in ["data mining", "graph", "recommendation"]):
                assigned = "KDD"
            else:
                assigned = "AAAI"
        
        if assigned and counts[assigned] < 150:
            paper['conference'] = assigned
            labeled_papers.append(paper)
            counts[assigned] += 1
            
    print("Labels count:", counts)
    return labeled_papers

def main():
    queries = [
        "cat:cs.CV",
        "cat:cs.CL",
        "cat:cs.LG",
        "cat:cs.AI",
        "cat:cs.DB",
        "cat:cs.IR"
    ]
    
    all_raw_papers = []
    for q in queries:
        print(f"Fetching papers for {q}...")
        papers = fetch_arxiv_papers(q, max_results=350)
        all_raw_papers.extend(papers)
        print(f"Fetched {len(papers)} papers.")
        
    labeled_papers = assign_conferences(all_raw_papers)
    
    df = pd.DataFrame(labeled_papers)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    df.to_csv("data/raw/papers_raw.csv", index=False)
    
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    df.to_csv("data/papers.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    
    print(f"Saved {len(df)} papers in papers.csv and {len(test_df)} in test.csv.")

if __name__ == "__main__":
    main()
