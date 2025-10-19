# Lightweight Wikidata SPARQL queries for knowledge grounding

import requests
import json
from typing import List, Dict, Optional


class WikidataRetriever:
    def __init__(self):
        self.sparql_endpoint = "https://query.wikidata.org/sparql"
        self.headers = {
            "User-Agent": "VLM-Knowledge-Retriever/1.0",
            "Accept": "application/sparql-results+json"
        }

    def search_entity(self, query: str, limit: int = 5) -> List[Dict]:
        """Search for entities by name"""
        sparql = f"""
        SELECT ?item ?itemLabel ?itemDescription WHERE {{
          SERVICE wikibase:mwapi {{
            bd:serviceParam wikibase:api "EntitySearch" .
            bd:serviceParam wikibase:endpoint "www.wikidata.org" .
            bd:serviceParam mwapi:search "{query}" .
            bd:serviceParam mwapi:language "en" .
            ?item wikibase:apiOutputItem mwapi:item .
            ?num wikibase:apiOrdinal true .
          }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
        }}
        ORDER BY ASC(?num)
        LIMIT {limit}
        """
        
        try:
            response = requests.get(
                self.sparql_endpoint,
                params={"query": sparql, "format": "json"},
                headers=self.headers,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            
            results = []
            for binding in data.get("results", {}).get("bindings", []):
                results.append({
                    "id": binding.get("item", {}).get("value", ""),
                    "label": binding.get("itemLabel", {}).get("value", ""),
                    "description": binding.get("itemDescription", {}).get("value", "")
                })
            return results
        except Exception as e:
            print(f"Wikidata search error: {e}")
            return []

    def get_entity_facts(self, entity_id: str) -> Dict:
        """Get basic facts about an entity"""
        sparql = f"""
        SELECT ?property ?propertyLabel ?value ?valueLabel WHERE {{
          wd:{entity_id} ?property ?value .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
          FILTER(?property != wd:P31)  # Exclude instance of for brevity
        }}
        LIMIT 10
        """
        
        try:
            response = requests.get(
                self.sparql_endpoint,
                params={"query": sparql, "format": "json"},
                headers=self.headers,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            
            facts = []
            for binding in data.get("results", {}).get("bindings", []):
                facts.append({
                    "property": binding.get("propertyLabel", {}).get("value", ""),
                    "value": binding.get("valueLabel", {}).get("value", "")
                })
            return {"entity_id": entity_id, "facts": facts}
        except Exception as e:
            print(f"Wikidata facts error: {e}")
            return {"entity_id": entity_id, "facts": []}

    def search_landmarks(self, location: str) -> List[Dict]:
        """Search for landmarks in a location"""
        sparql = f"""
        SELECT ?landmark ?landmarkLabel ?landmarkDescription WHERE {{
          ?landmark wdt:P31/wdt:P279* wd:Q41176 .  # Tourist attraction
          ?landmark wdt:P131* ?location .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
          FILTER(CONTAINS(LCASE(?locationLabel), LCASE("{location}")))
        }}
        LIMIT 5
        """
        
        try:
            response = requests.get(
                self.sparql_endpoint,
                params={"query": sparql, "format": "json"},
                headers=self.headers,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            
            landmarks = []
            for binding in data.get("results", {}).get("bindings", []):
                landmarks.append({
                    "id": binding.get("landmark", {}).get("value", ""),
                    "name": binding.get("landmarkLabel", {}).get("value", ""),
                    "description": binding.get("landmarkDescription", {}).get("value", "")
                })
            return landmarks
        except Exception as e:
            print(f"Landmark search error: {e}")
            return []

    def retrieve_knowledge(self, query: str, context: str = "") -> List[str]:
        """Main knowledge retrieval method"""
        # Extract potential entities from query
        entities = self.search_entity(query)
        
        knowledge_facts = []
        
        # Get facts for top entity
        if entities:
            top_entity = entities[0]
            facts = self.get_entity_facts(top_entity["id"].split("/")[-1])
            knowledge_facts.append(f"{top_entity['label']}: {top_entity['description']}")
            
            for fact in facts["facts"][:3]:  # Limit to 3 facts
                knowledge_facts.append(f"{fact['property']}: {fact['value']}")
        
        # If location mentioned, search for landmarks
        location_keywords = ["in", "at", "near", "location", "place", "city", "country"]
        if any(keyword in query.lower() for keyword in location_keywords):
            # Simple location extraction (could be improved with NER)
            words = query.lower().split()
            for i, word in enumerate(words):
                if word in location_keywords and i + 1 < len(words):
                    location = words[i + 1]
                    landmarks = self.search_landmarks(location)
                    for landmark in landmarks[:2]:  # Limit to 2 landmarks
                        knowledge_facts.append(f"Landmark: {landmark['name']} - {landmark['description']}")
                    break
        
        return knowledge_facts


# Example usage and testing
if __name__ == "__main__":
    retriever = WikidataRetriever()
    
    # Test queries
    test_queries = [
        "Eiffel Tower",
        "What is the capital of France?",
        "landmarks in Paris",
        "Albert Einstein"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        facts = retriever.retrieve_knowledge(query)
        for fact in facts:
            print(f"  - {fact}")
