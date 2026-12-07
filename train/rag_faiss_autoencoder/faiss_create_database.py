import faiss, sqlite3

import numpy as np
import matplotlib.pyplot as plt
import sys, os, time, math, random



def create_db(db_name):
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS targets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_path TEXT
        )
    """)
    conn.commit()
    return conn, cursor


def add_target(cursor, conn, target_path):
    cursor.execute("INSERT INTO targets (target_path) VALUES (?)", (target_path,))
    conn.commit()
    return cursor.lastrowid


def save_faiss_index(index, file_path):
    faiss.write_index(index, file_path)
    print(f"Faiss index saved to {file_path}")


def load_faiss_index(file_path):
    index = faiss.read_index(file_path)
    print(f"Faiss index loaded from {file_path}")
    return index


def create_or_load_faiss_index(file_path, dim=512, metric='L2', use_gpu=True):
    if os.path.exists(file_path):
        index = load_faiss_index(file_path)
    else:
        if metric == 'L2':
            index = faiss.IndexFlatL2(dim)
        elif metric == 'IP':
            index = faiss.IndexFlatIP(dim)
        elif metric == 'cosine':
            index = faiss.IndexFlatIP(dim)
        else:
            raise ValueError("Unsupported metric. Use 'L2', 'IP', or 'cosine'.")
        print(f"Created new Faiss index with metric: {metric}.")

    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
        print("Using GPU acceleration for Faiss index.")
    return index


def add_record(index, cursor, conn, input_vector, target_path, faiss_file, metric='L2', save_faiss=False):
    input_vector = np.array(input_vector, dtype='float32').reshape(1, -1)

    if metric == 'cosine':
        faiss.normalize_L2(input_vector)

    target_id = add_target(cursor, conn, target_path)

    while index.ntotal < target_id - 1:
        placeholder_vector = np.zeros((1, input_vector.shape[1]), dtype='float32')
        index.add(placeholder_vector)

    index.add(input_vector)
    print(f"Added target '{target_path}' with ID {target_id} to Faiss index and SQLite.")
    if save_faiss:
        save_faiss_index(faiss.index_gpu_to_cpu(index) if isinstance(index, faiss.GpuIndexFlat) else index,
                        faiss_file)


def query_most_similar(index, cursor, input_vector, metric='L2', top_k=1):
    input_vector = np.array(input_vector, dtype='float32').reshape(1, -1)

    if metric == 'cosine':
        faiss.normalize_L2(input_vector)

    distances, indices = index.search(input_vector, top_k)
    # print(f"[DEBUG] indices: {indices}, distances: {distances}")

    cursor.execute("SELECT id, target_path FROM targets ORDER BY id")
    all_targets = cursor.fetchall()

    id_to_path = {row[0]: row[1] for row in all_targets}

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx == -1:
            print("[WARNING] Faiss index returned -1, no match found.")
            continue

        db_id = idx + 1
        target_path = id_to_path.get(db_id)

        if target_path:
            results.append((target_path, dist))
        else:
            print(f"[WARNING] No matching target_path found for index {idx} in SQLite.")

    if not results:
        print("[WARNING] Query returned no similar vectors.")
    return results


if __name__ == '__main__':
    import train.train_config as train_config

    db_name = train_config.train_rag_config['db_name']
    conn, cursor = create_db(db_name)
    dim = 8 * 15 * 45
    metric = 'cosine'  # 可选择 'L2', 'IP', 或 'cosine'
    faiss_file = train_config.train_rag_config['faiss_file']
    
    index = create_or_load_faiss_index(file_path=faiss_file, dim=dim, metric=metric, use_gpu=True)

    
    ####################################################################################
    # 添加数据
    files = os.listdir(train_config.faiss_index_storge_path)
    random.seed(42)
    num_to_select = 20000 
    selected_files = files # random.sample(files, num_to_select)

    
    this_time = time.time()
    for i, file in enumerate(selected_files):
        add_record(
            index, 
            cursor, 
            conn, 
            np.load(train_config.faiss_index_storge_path + file), 
            file.replace('.npy',''), 
            faiss_file=faiss_file, 
            metric=metric, 
            save_faiss=(True if (i+1)%10==0 else False)
        )
        print(f'\t [{i:05d}/[{num_to_select}]{(time.time()-this_time)/(i+1)*(num_to_select-i)/3600:.2f}h record done!')
        
    conn.close()


# python -m train.rag_faiss_autoencoder.faiss_create_database




    
