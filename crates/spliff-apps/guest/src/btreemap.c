// Order-four B-tree. Each inserted key is distinct. Every non-root node
// has at least one entry, so one zero-initialized node per key suffices.
typedef unsigned U;
typedef unsigned long Wide;
typedef struct { U key, value; } Entry;
typedef struct Node {
    U n;
    Entry entries[3];
    struct Node *child[4];
} Node;
static Node pool[16384];
static U used;

// Last word of the flat image. The host sets this before hashing the ROM.
static const volatile U ops __attribute__((section(".data"))) = 16;

static void split(Node *p, U i) {
    Node *left = p->child[i], *right = &pool[used++];
    right->entries[0] = left->entries[2];
    right->child[0] = left->child[2];
    right->child[1] = left->child[3];
    left->n = right->n = 1;
    for (U j = p->n; j > i; --j) {
        p->entries[j] = p->entries[j-1];
        p->child[j+1] = p->child[j];
    }
    p->entries[i] = left->entries[1];
    p->child[i+1] = right;
    ++p->n;
}

static U lower_bound(const Node *p, U key) {
    U i = 0;
    while (i < p->n && p->entries[i].key < key)
        ++i;
    return i;
}

static Node *insert(Node *root, Entry item) {
    if (root->n == 3) {
        Node *parent = &pool[used++];
        parent->child[0] = root;
        split(parent, 0);
        root = parent;
    }
    Node *p = root;
    while (p->child[0]) {
        U i = lower_bound(p, item.key);
        if (p->child[i]->n == 3) {
            split(p, i);
            i += item.key > p->entries[i].key;
        }
        p = p->child[i];
    }
    U i = lower_bound(p, item.key);
    for (U j = p->n; j > i; --j)
        p->entries[j] = p->entries[j-1];
    p->entries[i] = item;
    ++p->n;
    return root;
}

static U lookup(const Node *p, U key) {
    while (p) {
        U i = lower_bound(p, key);
        if (i < p->n && p->entries[i].key == key)
            return p->entries[i].value;
        p = p->child[i];
    }
    return 0;
}

// Remove the first entry and its left subtree, retaining the right one.
static Entry shift(Node *p) {
    Entry first = p->entries[0];
    for (U i = 1; i < p->n; ++i)
        p->entries[i-1] = p->entries[i];
    for (U i = 0; i < p->n; ++i)
        p->child[i] = p->child[i+1];
    --p->n;
    return first;
}

static Entry pop_min(Node **root) {
    Node *p = *root;
    while (p->child[0]) {
        Node *left = p->child[0], *right = p->child[1];
        if (left->n == 1) {
            // Borrow the separator and rotate its replacement from the
            // right sibling, or merge both children through the separator.
            left->entries[1] = p->entries[0];
            left->child[2] = right->child[0];
            if (right->n > 1) {
                p->entries[0] = shift(right);
                left->n = 2;
            } else {
                left->entries[2] = right->entries[0];
                left->child[3] = right->child[1];
                left->n = 3;
                shift(p);
                p->child[0] = left;
                if (!p->n)
                    *root = left;
            }
        }
        p = left;
    }
    return shift(p);
}

// Sum the key/value pairs in [0x2000, 0xc000), pruning disjoint subtrees.
static Wide range_sum(const Node *p) {
    if (!p)
        return 0;
    U i = lower_bound(p, 0x2000);
    Wide sum = range_sum(p->child[i]);
    while (i < p->n && p->entries[i].key < 0xc000) {
        Entry e = p->entries[i++];
        sum += ((Wide)e.key << 32) | e.value;
        sum += range_sum(p->child[i]);
    }
    return sum;
}

static U key(U i) {
    return (40503 * i + 137) & 65535;
}

Wide guest(void) {
    U n = ops;
    Node *root = &pool[used++];
    for (U i = 0; i < n; ++i)
        root = insert(root, (Entry){key(i), (i + 1) * 2654435761u});
    Wide checksum = 0;
    for (U i = n; i > 0; --i)
        checksum = (checksum << 5) ^ (checksum >> 59) ^ lookup(root, key(i-1));
    for (U i = 0; i < n; i += 4) {
        Entry e = pop_min(&root);
        checksum += ((Wide)e.key << 32) | e.value;
    }
    checksum ^= range_sum(root);
    volatile Wide *out = (volatile Wide *)0x300000;
    out[0] = checksum;
    out[1] = n;
    return checksum;
}
