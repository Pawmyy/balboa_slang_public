import numpy as np

INVALID_TRIANGLE = np.uint32(0xFFFFFFFF)


# Copied from HW4 (which was copied from HW3).
# Two changes for balboa++:
# 1. I also return the permutation of the triangles, so that the
#    per-triangle data (material, object id) can be reordered the same way.
# 2. I record the depth of every node so that we can refit the BVH
#    bottom-up on the GPU, one level at a time.
def build_bvh(vertices, faces, bvh_nodes, depths=None):
    # A recursive BVH builder that split the longest axis
    # using the median of the centroids. The leaf nodes
    # have maximum of 4 triangles.
    # Returns (reordered faces, order) where faces_new = faces[order].

    assert len(faces) > 0
    # Needs a copy because we will sort them during the recursion
    faces = faces.copy()
    order = np.arange(len(faces))
    centers = vertices[faces].mean(axis=1)

    def build(begin, end, depth):
        node_id = len(bvh_nodes)
        # Important: append a node first
        # before the recursion, so that the order
        # is preorder
        bvh_nodes.append(None)
        if depths is not None:
            depths.append(depth)

        # Bounding box of all triangles in this node
        points = vertices[faces[begin:end]].reshape(-1, 3)
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)

        # Stop recursion if the node has fewer than 4 triangles
        is_leaf = end - begin <= 4
        if not is_leaf:
            # Find the longest axis
            c = centers[begin:end]
            axis = np.argmax(c.max(axis=0) - c.min(axis=0))

            # Sort triangles by their centroids
            perm = np.argsort(c[:, axis], kind="stable")
            faces[begin:end] = faces[begin:end][perm]
            order[begin:end] = order[begin:end][perm]
            centers[begin:end] = c[perm]

            # Split
            mid = (begin + end) // 2
            build(begin, mid, depth + 1)
            build(mid, end, depth + 1)

        bvh_nodes[node_id] = {
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            "next_index": len(bvh_nodes),
            "triangle_begin": begin,
            "triangle_end": end,
            "is_leaf": is_leaf,
        }

        return node_id

    build(0, len(faces), 0)
    return faces, order
