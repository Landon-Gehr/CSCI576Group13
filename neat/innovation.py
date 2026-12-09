from neat.genes import ConnectionGene


# Shared by the whole population so that the same structural mutation gets the same number in
# every genome; that is what lets crossover and speciation line up genes from different genomes.
# The mapping is kept for the whole run (not reset per generation), which is simpler and stricter.
class InnovationTracker:
    def __init__(self, num_inputs, num_outputs):
        # Node ids 0..num_inputs-1 are inputs, the next num_outputs ids are outputs.
        self.next_node_id = num_inputs + num_outputs
        self.next_innovation = 0
        self.connection_innovations = {}
        self.split_node_ids = {}
        # For every node made by a split: the innovation of the connection it split. Lets separate
        # trackers (parallel populations) be merged by structure (merge_trackers).
        self.node_origins = {}

    # Same (source, target) pair -> same innovation number, new pairs get the next number.
    def get_connection_innovation(self, source_id, target_id):
        key = (source_id, target_id)
        if key not in self.connection_innovations:
            self.connection_innovations[key] = self.next_innovation
            self.next_innovation += 1
        return self.connection_innovations[key]

    # Continue numbering after an existing genome (e.g. one loaded from another run to seed a new
    # population): its connections keep their innovation numbers, new genes get numbers above all of them.
    def register_genome(self, genome):
        for connection in genome.connections.values():
            self.connection_innovations[(connection.source_id, connection.target_id)] = connection.innovation
        self.next_innovation = max([self.next_innovation] + [innovation + 1 for innovation in genome.connections])
        self.next_node_id = max([self.next_node_id] + [node_id + 1 for node_id in genome.nodes])

    # Splitting the same connection gives the same new node id in every genome. If this genome
    # already has that node (it split the connection before), hand out a fresh id instead.
    def get_split_node_id(self, split_connection_innovation, existing_node_ids):
        node_id = self.split_node_ids.get(split_connection_innovation)
        if node_id is None or node_id in existing_node_ids:
            node_id = self.next_node_id
            self.next_node_id += 1
            self.split_node_ids.setdefault(split_connection_innovation, node_id)
            self.node_origins[node_id] = split_connection_innovation
        return node_id


# Merge the separate trackers of parallel populations into ONE new tracker and renumber every genome
# into it (in place). Independent trackers hand out the same numbers for different genes, so genes are
# matched by structure instead: a connection is its (source node, target node) pair, and a node made by
# a split is "the k-th node made by splitting connection c" (k counts repeats of the same split inside
# one tracker, in creation order). Nodes no tracker made (inputs, outputs, initial hidden nodes) have
# the same ids everywhere and keep them. Identical structures get identical numbers in every
# population; each network computes exactly what it did before.
def merge_trackers(trackers, populations, num_inputs, num_outputs):
    merged = InnovationTracker(num_inputs, num_outputs)
    base_node_ids = {node_id for genomes in populations for genome in genomes for node_id in genome.nodes
                     if not any(node_id in tracker.node_origins for tracker in trackers)}
    merged.next_node_id = max([merged.next_node_id] + [node_id + 1 for node_id in base_node_ids])
    merged_node_ids_by_key = {}

    for tracker, genomes in zip(trackers, populations):
        connection_by_innovation = {innovation: pair for pair, innovation in tracker.connection_innovations.items()}
        node_map = {node_id: node_id for node_id in base_node_ids}
        repeats = {}
        # A split connection is older than the node made from it, so its end nodes are mapped first.
        for node_id in sorted(tracker.node_origins):
            source_id, target_id = connection_by_innovation[tracker.node_origins[node_id]]
            merged_split = merged.get_connection_innovation(node_map[source_id], node_map[target_id])
            repeat = repeats.get(merged_split, 0)
            repeats[merged_split] = repeat + 1
            key = (merged_split, repeat)
            if key not in merged_node_ids_by_key:
                merged_node_ids_by_key[key] = merged.next_node_id
                merged.node_origins[merged.next_node_id] = merged_split
                merged.split_node_ids.setdefault(merged_split, merged.next_node_id)
                merged.next_node_id += 1
            node_map[node_id] = merged_node_ids_by_key[key]

        for genome in genomes:
            for node in genome.nodes.values():
                node.node_id = node_map[node.node_id]
            genome.nodes = {node.node_id: node for node in genome.nodes.values()}
            connections = {}
            for connection in genome.connections.values():
                source_id, target_id = node_map[connection.source_id], node_map[connection.target_id]
                innovation = merged.get_connection_innovation(source_id, target_id)
                connections[innovation] = ConnectionGene(innovation, source_id, target_id, connection.weights,
                                                         connection.enabled)
            genome.connections = connections
    return merged
