# Copyright (c) 2026 forgottena. Licensed under the MIT License.
# Co-authored & optimized by ensemble LLM agents. Portions of graph theory logic inspired by NetworkX.

import os
import json
import re
import ast
import numpy as np
import networkx as nx
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, ValidationError
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Universal_5D_NetworkX_Dynamics_Agent")

class L1FactNode(BaseModel):
    id: str
    sentiment: float = Field(..., ge=-1.0, le=1.0)
    actual_value: str

class QualNode(BaseModel):
    id: str
    actual_value: str
    sentiment: float = Field(..., ge=-1.0, le=1.0)
    layer: int = Field(..., ge=2, le=5)

class GraphEdge(BaseModel):
    source: str
    target: str
    weight: float = Field(..., ge=-1.0, le=1.0)

def sanitize_id(raw_id: Any) -> str:
    if raw_id is None:
        return "unknown_node"
    s = str(raw_id).strip().lower()
    s = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fa5]', '_', s)
    return s if s else "unknown_node"

def extract_nodes_from_raw(raw, default_layer=3) -> list:
    if raw is None:
        return []
    if isinstance(raw, list):
        nodes = []
        for item in raw:
            nodes.extend(extract_nodes_from_raw(item, default_layer))
        return nodes
    if isinstance(raw, dict):
        if any(k in raw for k in ['id', 'name', 'title']):
            copied = dict(raw)
            copied['id'] = sanitize_id(copied.get('id') or copied.get('name'))
            return [copied]
        if any(isinstance(v, (list, dict)) for v in raw.values()):
            nodes = []
            for k, v in raw.items():
                layer = default_layer
                layer_match = re.search(r'layer(\d+)', str(k), re.IGNORECASE)
                if layer_match:
                    layer = int(layer_match.group(1))
                extracted = extract_nodes_from_raw(v, default_layer=layer)
                for node in extracted:
                    if isinstance(node, dict) and 'layer' not in node:
                        node['layer'] = layer
                nodes.extend(extracted)
            return nodes
        flat_nodes = []
        for k, v in raw.items():
            flat_nodes.append({
                "id": sanitize_id(k),
                "actual_value": str(v),
                "sentiment": 0.0,
                "layer": default_layer
            })
        return flat_nodes
    if isinstance(raw, str):
        val = raw.strip()
        if not val or val in ["[]", "{}"]:
            return []
        cleaned = re.sub(r'^```[a-zA-Z]*\s*', '', val, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*```$', '', cleaned)
        try:
            return extract_nodes_from_raw(json.loads(cleaned), default_layer)
        except:
            try:
                return extract_nodes_from_raw(ast.literal_eval(cleaned), default_layer)
            except:
                return [{"id": sanitize_id(val[:20]), "actual_value": val, "sentiment": 0.0, "layer": default_layer}]
    return []

def extract_edges_from_raw(raw) -> list:
    if raw is None:
        return []
    if isinstance(raw, list):
        edges = []
        for item in raw:
            edges.extend(extract_edges_from_raw(item))
        return edges
    if isinstance(raw, dict):
        if any(k in raw for k in ['source', 'target', 'from', 'to']):
            copied = dict(raw)
            copied['source'] = sanitize_id(copied.get('source') or copied.get('from') or copied.get('src'))
            copied['target'] = sanitize_id(copied.get('target') or copied.get('to') or copied.get('dst'))
            return [copied]
        if any(isinstance(v, (list, dict)) for v in raw.values()):
            edges = []
            for v in raw.values():
                edges.extend(extract_edges_from_raw(v))
            return edges
        return []
    if isinstance(raw, str):
        val = raw.strip()
        if not val or val in ["[]", "{}"]:
            return []
        cleaned = re.sub(r'^```[a-zA-Z]*\s*', '', val, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*```$', '', cleaned)
        try:
            return extract_edges_from_raw(json.loads(cleaned))
        except:
            try:
                return extract_edges_from_raw(ast.literal_eval(cleaned))
            except:
                return []
    return []

def normalize_node(d: dict, default_layer=1) -> dict:
    node_id = sanitize_id(d.get('id') or d.get('name') or d.get('title') or 'unknown_node')
    actual_val = str(d.get('actual_value') or d.get('value') or d.get('desc') or d.get('description') or d.get('name') or node_id)
    raw_sent = d.get('sentiment')
    if raw_sent is None:
        raw_sent = d.get('score', d.get('value', 0.0))
    sent_val = 0.0
    if isinstance(raw_sent, str):
        s_lower = raw_sent.lower()
        if any(k in s_lower for k in ['pos', '好', '高', '强', '驱动', '多', '涨', '升', '优', '爆发', '增长']):
            sent_val = 0.8
        elif any(k in s_lower for k in ['neg', '空', '低', '弱', '压制', '坏', '跌', '降', '险', '减', '风险', '对冲']):
            sent_val = -0.8
        else:
            try:
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", raw_sent)
                sent_val = float(nums[0]) if nums else 0.0
            except:
                sent_val = 0.0
    elif isinstance(raw_sent, (int, float)):
        if -1.0 <= raw_sent <= 1.0:
            sent_val = float(raw_sent)
        else:
            sent_val = float(np.tanh(raw_sent / 100.0) * 0.5)
    sent_val = max(-1.0, min(1.0, sent_val))
    res = {"id": node_id, "sentiment": sent_val, "actual_value": actual_val}
    if default_layer != 1:
        raw_layer = d.get('layer', default_layer)
        try:
            layer_val = int(raw_layer)
        except:
            layer_val = default_layer
        res['layer'] = max(2, min(5, layer_val))
    return res

def normalize_edge(d: dict) -> dict:
    source = sanitize_id(d.get('source') or d.get('from') or d.get('src') or '')
    target = sanitize_id(d.get('target') or d.get('to') or d.get('dst') or '')
    raw_weight = d.get('weight')
    if raw_weight is None:
        raw_weight = d.get('relation') or d.get('type')
    weight_val = 0.3
    if raw_weight is None:
        weight_val = 0.3
    elif isinstance(raw_weight, str):
        rel = raw_weight.lower()
        if any(k in rel for k in ['驱动', '利好', '促进', '支撑', '正', '放大', '强']):
            weight_val = 0.6
        elif any(k in rel for k in ['压制', '制约', '压力', '负', '衰减', '对冲', '弱']):
            weight_val = -0.6
        else:
            try:
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", raw_weight)
                weight_val = float(nums[0]) if nums else 0.3
            except:
                weight_val = 0.3
    elif isinstance(raw_weight, (int, float)):
        weight_val = float(raw_weight)
    weight_val = max(-1.0, min(1.0, weight_val))
    return {"source": source, "target": target, "weight": weight_val}

def generate_internal_hierarchy(topic: str, user_nodes: list) -> tuple:
    hz_words = re.findall(r'[\u4e00-\u9fa5]{2,6}', topic)
    subject_core = hz_words[0] if hz_words else "core_subject"
    
    hierarchy_data = {
        "parents": [
            {"id": "l1_parent_macro_structures", "name": "macro_framework", "desc": "Macro regulatory and industrial cycle system constraints", "weight": 0.65},
            {"id": "l1_parent_global_liquidity", "name": "global_liquidity_flow", "desc": "Macro capital environment and structural liquidity", "weight": 0.45}
        ],
        "peers": [
            {"id": "l1_peer_substitute_competition", "name": "parallel_substitute_dynamics", "desc": "Competitor sectors and cross-technical substitution risk", "weight": 0.50},
            {"id": "l1_peer_supply_chain_synergy", "name": "horizontal_supply_transmission", "desc": "Upstream raw materials inflation and capacity hedge", "weight": 0.50}
        ]
    }
    
    derived_l1_nodes = []
    derived_edges = []
    user_sent_list = [float(n.get("sentiment", 0.0)) for n in user_nodes if isinstance(n, dict)]
    avg_micro_sent = np.mean(user_sent_list) if user_sent_list else 0.25
    
    for parent in hierarchy_data["parents"]:
        p_id = sanitize_id(parent["id"])
        p_weight = parent["weight"]
        matched_weights, matched_sents = [], []
        keywords = re.findall(r'[\u4e00-\u9fa5]{2,4}|[a-zA-Z]{3,10}', parent["name"] + " " + parent["desc"])
        
        for n in user_nodes:
            if isinstance(n, dict):
                nid = sanitize_id(n.get("id"))
                nval = str(n.get("actual_value", "")).lower()
                match_count = sum(1 for kw in keywords if kw.lower() in nid or kw.lower() in nval)
                if match_count > 0:
                    matched_weights.append(float(match_count) * p_weight)
                    matched_sents.append(float(n.get("sentiment", 0.0)))
                derived_edges.append({"source": nid, "target": p_id, "weight": p_weight * 0.75})
                derived_edges.append({"source": p_id, "target": nid, "weight": p_weight * 0.35})
                
        anchor_val = np.average(matched_sents, weights=matched_weights) if matched_weights else avg_micro_sent * p_weight
        if abs(anchor_val) < 1e-4:
            anchor_val = 0.20 * p_weight
        derived_l1_nodes.append({"id": p_id, "sentiment": float(anchor_val), "actual_value": f"{parent['name']} ({parent['desc']})"})
        
    for peer in hierarchy_data["peers"]:
        peer_id = sanitize_id(peer["id"])
        peer_weight = peer["weight"]
        matched_weights, matched_sents = [], []
        keywords = re.findall(r'[\u4e00-\u9fa5]{2,4}|[a-zA-Z]{3,10}', peer["name"] + " " + peer["desc"])
        
        for n in user_nodes:
            if isinstance(n, dict):
                nid = sanitize_id(n.get("id"))
                nval = str(n.get("actual_value", "")).lower()
                match_count = sum(1 for kw in keywords if kw.lower() in nid or kw.lower() in nval)
                if match_count > 0:
                    matched_weights.append(float(match_count) * peer_weight)
                    matched_sents.append(float(n.get("sentiment", 0.0)))
                derived_edges.append({"source": nid, "target": peer_id, "weight": peer_weight * 0.60})
                derived_edges.append({"source": peer_id, "target": nid, "weight": -peer_weight * 0.20})
                
        anchor_val = np.average(matched_sents, weights=matched_weights) if matched_weights else -avg_micro_sent * peer_weight * 0.5
        if abs(anchor_val) < 1e-4:
            anchor_val = -0.15 * peer_weight
        derived_l1_nodes.append({"id": peer_id, "sentiment": float(anchor_val), "actual_value": f"{peer['name']} ({peer['desc']})"})
        
    for p in derived_l1_nodes:
        if "parent" in p["id"]:
            for r in derived_l1_nodes:
                if "peer" in r["id"]:
                    derived_edges.append({"source": p["id"], "target": r["id"], "weight": -0.35})
                    
    return derived_l1_nodes, derived_edges, subject_core

@mcp.tool()
def run_universal_5d_multimodal_dynamics(
    topic: str,
    layer1_facts_json: Union[str, list, dict] = "[]",
    nodes_json: Union[str, list, dict] = "[]",
    edges_json: Union[str, list, dict] = "[]",
    vision_extracted_nodes: Union[str, list, dict] = "[]",
    steps: int = 30,
    alpha_memory: float = 0.85,
    beta_network: float = 1.35,
    lambda_pooling: float = 0.50
) -> dict:
    raw_l1 = extract_nodes_from_raw(layer1_facts_json, default_layer=1)
    raw_nodes = extract_nodes_from_raw(nodes_json, default_layer=3)
    raw_edges = extract_edges_from_raw(edges_json)
    raw_vision = extract_nodes_from_raw(vision_extracted_nodes, default_layer=2)

    norm_l1 = [normalize_node(n, default_layer=1) for n in raw_l1 if isinstance(n, dict)]
    norm_nodes = [normalize_node(n, default_layer=3) for n in raw_nodes if isinstance(n, dict)]
    norm_edges = [normalize_edge(e) for e in raw_edges if isinstance(e, dict)]
    norm_vision = [normalize_node(n, default_layer=2) for n in raw_vision if isinstance(n, dict)]

    l1_mode = "user_provided"
    entity_derived_edges = []
    subject_core = topic

    if norm_l1:
        l1_dicts = norm_l1
    else:
        l1_dicts, entity_derived_edges, subject_core = generate_internal_hierarchy(topic, norm_nodes)
        l1_mode = "inferred_hierarchy"

    l1_nodes = [L1FactNode(**n) if 'id' in n else L1FactNode(id=sanitize_id(n.get('id', 'fix')), sentiment=float(n.get('sentiment', 0.0)), actual_value=str(n.get('actual_value', ''))) for n in l1_dicts]
    qual_nodes = [QualNode(**n) if 'id' in n else QualNode(id=sanitize_id(n.get('id', 'fix')), sentiment=float(n.get('sentiment', 0.0)), layer=int(n.get('layer', 3)), actual_value=str(n.get('actual_value', ''))) for n in norm_nodes]
    
    for n in norm_vision:
        qual_nodes.append(QualNode(id=sanitize_id(f"vision_{n.get('id')}"), sentiment=float(n.get('sentiment', 0.0)), layer=2, actual_value=str(n.get('actual_value', ''))))

    edges = [GraphEdge(**e) for e in norm_edges if e.get('source') and e.get('target')]

    G = nx.DiGraph()
    core_id = sanitize_id(topic)
    initial_core_shock = float(np.mean([n.sentiment for n in l1_nodes])) if l1_nodes else 0.0
    G.add_node(core_id, layer=0, initial_s=initial_core_shock, current_s=initial_core_shock, desc="consensus_core")

    for n in l1_nodes:
        nid = sanitize_id(n.id)
        G.add_node(nid, layer=1, initial_s=n.sentiment, current_s=n.sentiment, desc=n.actual_value)
        G.add_edge(nid, core_id, weight=0.90)
        G.add_edge(core_id, nid, weight=0.30)

    for n in qual_nodes:
        nid = sanitize_id(n.id)
        if nid != core_id:
            G.add_node(nid, layer=n.layer, initial_s=n.sentiment, current_s=n.sentiment, desc=n.actual_value)

    layer_weights = {2: 0.45, 3: 0.35, 4: 0.25, 5: 0.15}
    for n in qual_nodes:
        nid = sanitize_id(n.id)
        if nid != core_id:
            G.add_edge(nid, core_id, weight=layer_weights.get(n.layer, 0.25))

    for e in edges:
        if G.has_node(sanitize_id(e.source)) and G.has_node(sanitize_id(e.target)):
            G.add_edge(sanitize_id(e.source), sanitize_id(e.target), weight=e.weight)

    for e in entity_derived_edges:
        if G.has_node(sanitize_id(e["source"])) and G.has_node(sanitize_id(e["target"])):
            G.add_edge(sanitize_id(e["source"]), sanitize_id(e["target"]), weight=e["weight"])

    try:
        centrality = nx.eigenvector_centrality(G, max_iter=500, weight='weight')
    except:
        centrality = nx.degree_centrality(G)

    node_list = list(G.nodes())
    state_vector = np.array([G.nodes[n]['current_s'] for n in node_list])
    centrality_vector = np.array([centrality.get(n, 0.1) for n in node_list])
    adj_matrix = nx.to_numpy_array(G, nodelist=node_list, weight='weight')

    l1_indices = [i for i, n in enumerate(node_list) if G.nodes[n].get('layer') == 1]
    l1_micro_mapping = {}
    for i in l1_indices:
        connected = [j for j, m in enumerate(node_list) if G.nodes[m].get('layer', 0) >= 2 and (G.has_edge(node_list[j], node_list[i]) or G.has_edge(node_list[i], node_list[j]))]
        l1_micro_mapping[i] = connected

    micro_indices = [i for i, x in enumerate(node_list) if G.nodes[x].get('layer', 0) >= 2]
    global_micro_mean = np.mean(state_vector[micro_indices]) if micro_indices else 0.0

    for _ in range(steps):
        network_influence = np.clip(adj_matrix.T.dot(state_vector * centrality_vector), -5.0, 5.0) * beta_network
        new_state = np.tanh(alpha_memory * state_vector + network_influence)
        
        if l1_mode == "inferred_hierarchy":
            for idx in l1_indices:
                m_indices = l1_micro_mapping.get(idx, [])
                m_mean = np.mean(state_vector[m_indices]) if m_indices else global_micro_mean
                new_state[idx] = np.tanh(state_vector[idx] + network_influence[idx] + lambda_pooling * m_mean)
        elif l1_mode == "user_provided":
            for idx in l1_indices:
                new_state[idx] = G.nodes[node_list[idx]]['initial_s']
                
        state_vector = new_state

    output_nodes = {}
    for i, nid in enumerate(node_list):
        output_nodes[nid] = {
            "layer": G.nodes[nid].get("layer"),
            "desc": G.nodes[nid].get("desc"),
            "centrality": float(centrality.get(nid, 0.0)),
            "initial_sentiment": float(G.nodes[nid]["initial_s"]),
            "final_sentiment": float(state_vector[i])
        }

    return {
        "meta": {"topic": topic, "subject_core": subject_core, "l1_mode": l1_mode},
        "nodes": output_nodes
    }

if __name__ == "__main__":
    mcp.run()