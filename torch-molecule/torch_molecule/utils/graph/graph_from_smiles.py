import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen
from sqlalchemy import func
from .features import atom_to_feature_vector, bond_to_feature_vector
from .features import getmaccsfingerprint, getmorganfingerprint
from ..generic.pseudo_tasks import PSEUDOTASK


def uniform_pos_mapper(left, right, bins):
    """
    Maps a position (x, y) to a grid cell index for categorical encoding.
    """
    bin_size = (right - left) / bins
    space = np.linspace(left - bin_size / 2, right + bin_size / 2, bins + 1)

    def func(pos):
        return np.digitize(pos, space) - 1

    return func


def add_fingerprint_feature(mol, feature_type, get_fingerprint_fn):
    if feature_type is None:
        return None
    fingerprint = get_fingerprint_fn(mol)
    return np.expand_dims(np.array(fingerprint, dtype="int8"), axis=0)


def get_augmented_property(mol, properties):
    if mol is None:
        return None

    supported_properties = set(PSEUDOTASK.keys())
    unsupported = set(properties) - supported_properties
    if unsupported:
        raise ValueError(
            f"Unsupported properties: {unsupported}. Supported properties are: {supported_properties}"
        )

    augmented_property = []
    if "maccs" in properties:
        maccs = getmaccsfingerprint(mol)
        augmented_property.extend(maccs)
    if "morgan" in properties:
        mgf = getmorganfingerprint(mol)
        augmented_property.extend(mgf)
    if "logP" in properties:
        logp = Crippen.MolLogP(mol)
        augmented_property.append(logp)
    return augmented_property


def graph_from_smiles(
    graph_data,
    properties,
    augmented_features=None,
    augmented_properties=None,
    x_pos_mapper=None,
    y_pos_mapper=None,
    x_range=(0, 100),
    y_range=(0, 100),
    pos_bins=10,
):
    if x_pos_mapper is None:
        x_pos_mapper = uniform_pos_mapper(x_range[0], x_range[1], pos_bins)
    if y_pos_mapper is None:
        y_pos_mapper = uniform_pos_mapper(y_range[0], y_range[1], pos_bins)

    node_features_list = []
    node_id_list = []
    for i, node in enumerate(graph_data.nodes(data=True)):
        node_id = node[0]
        node_id_list.append(node_id)
        if isinstance(node_id, tuple):
            _, c = node_id
            node_endpoint_type = int(c)
        else:
            node_endpoint_type = 0
        arch_type = node[1].get("arch_type", None)
        if arch_type == "Wall":
            arch_type_idx = 0 + node_endpoint_type
        elif arch_type == "Window":
            arch_type_idx = 2 + node_endpoint_type
        elif arch_type == "Door":
            arch_type_idx = 4
        elif arch_type == "Column":
            arch_type_idx = 5
        else:
            raise ValueError(f"Unknown arch_type: {arch_type}")

        pos = node[1].get("pos", None)
        if pos is not None and x_pos_mapper is not None:
            x_pos = x_pos_mapper(pos[0])
        else:
            x_pos = 0

        if pos is not None and y_pos_mapper is not None:
            y_pos = y_pos_mapper(pos[1])
        else:
            y_pos = 0

        node_feature = [
            arch_type_idx,
            x_pos,
            y_pos,
        ]
        node_features_list.append(node_feature)
    x = np.array(node_features_list, dtype=np.int64)

    node_id_to_index = {node_id: i for i, node_id in enumerate(node_id_list)}

    # bonds
    num_bond_features = 1  # edge type, length
    if len(graph_data.edges) > 0:  # graph has bonds
        edges_list = []
        edge_features_list = []
        for edge in graph_data.edges(data=True):
            i = node_id_to_index[edge[0]]
            j = node_id_to_index[edge[1]]

            edge_feature = [
                {"adjacency": 0, "wall": 1, "window": 2}.get(edge[2].get("type").value, -1)
            ]
            # add edges in both directions
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = np.array(edges_list, dtype=np.int64).T

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = np.array(edge_features_list, dtype=np.int64)

    else:  # mol has no bonds
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_attr = np.empty((0, num_bond_features), dtype=np.int64)

    graph = dict()
    graph["edge_index"] = edge_index
    graph["edge_feat"] = edge_attr
    graph["node_feat"] = x
    graph["num_nodes"] = len(x)

    # Handle properties and augmented properties
    props_list = []
    if properties is not None:
        props_list.append(np.array(properties, dtype=np.float32))
    if augmented_properties is not None and False:
        aug_props = get_augmented_property(mol, augmented_properties)
        if aug_props:
            props_list.append(np.array(aug_props, dtype=np.float32))
    if props_list:
        combined_props = np.concatenate(props_list)
        graph["y"] = combined_props.reshape(1, -1)
    else:
        graph["y"] = np.full((1, 1), np.nan, dtype=np.float32)

    # Handle augmented features
    # if augmented_features is not None:
    #     graph["morgan"] = add_fingerprint_feature(
    #         mol, "morgan" if "morgan" in augmented_features else None, getmorganfingerprint
    #     )
    #     graph["maccs"] = add_fingerprint_feature(
    #         mol, "maccs" if "maccs" in augmented_features else None, getmaccsfingerprint
    #     )
    # else:
    #     graph["morgan"] = None
    #     graph["maccs"] = None

    return graph

    # except Exception as e:
    #     print(f"Error: {e} during converting {smiles_or_mol} to graph")
    #     return None
