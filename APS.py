# this is the core code of APS module
import numpy as np
import cv2
from sklearn.cluster import KMeans
import similaritymeasures
import math

def calculate_frechet_distance(points1, points2):
    # 计算 Fréchet 距离
    return similaritymeasures.frechet_dist(points1, points2)

def convert_distance_to_similarity(distance, patch_size , alpha=0.01):
    # return math.exp(-alpha * distance)
    similarity = 1.0 - distance / patch_size
    if math.isinf(distance) or similarity < 0.0:
        similarity = 0.0
    return similarity

def calculate_dice_score(binary_image1, binary_image2):
    binary_image1 = (binary_image1 == 255).astype(int)
    binary_image2 = (binary_image2 == 255).astype(int)
    intersection = np.logical_and(binary_image1, binary_image2).sum()
    total = binary_image1.sum() + binary_image2.sum()
    if total == 0:
        return 1.0
    dice_score = 2. * intersection / total
    return dice_score

def edge_detect(image, max_points=1000, canny_low=100, canny_high=200):
    edges = cv2.Canny(image, canny_low, canny_high)

    if max_points is None:
        return edges
    
    edge_points = np.argwhere(edges > 0)
    if len(edge_points) > max_points:
        step = max(1, len(edge_points) // max_points)
        sampled_edges = np.zeros_like(edges)
        sampled_points = edge_points[::step][:max_points]
        sampled_edges[sampled_points[:, 0], sampled_points[:, 1]] = 255
        return sampled_edges
    
    return edges

def APS(local_learner, global_learner, u_domain_datasets, domain_num, budget, args):
    # patch_size is 256 for fundus dataset and 384 for prostate dataset and 288 for MNMS dataset
    patch_size = 256 if 'fundus' in args.dataset else (384 if 'prostate' in args.dataset else 288)
    
    pseudo_label = [[] for _ in range(domain_num)]
    for i in range(domain_num):
        local_labels = []
        for iter_num in range(len(u_domain_datasets[i + 1])):
            ulb_data = u_domain_datasets[i + 1][iter_num]['image'].unsqueeze(0).cuda()
            ulb_output = local_learner(ulb_data).detach()
            local_labels.append(ulb_output)
        pseudo_label[i] = local_labels

    global_pseudo_label = [[] for _ in range(domain_num)]
    for i in range(domain_num):
        global_labels = []
        for iter_num in range(len(u_domain_datasets[i + 1])):
            ulb_data = u_domain_datasets[i + 1][iter_num]['image'].unsqueeze(0).cuda()
            ulb_output = global_learner.model(ulb_data).detach()
            global_labels.append(ulb_output)
        global_pseudo_label[i] = global_labels

    all_confidence_scores = []
    all_indices = []
    for i in range(domain_num):
        confidence_score_list = []
        for iter_num in range(len(u_domain_datasets[i + 1])):
            image1 = pseudo_label[i][iter_num].squeeze().cpu().numpy()
            image2 = global_pseudo_label[i][iter_num].squeeze().cpu().numpy()
            
            confidence_score_channel = []
            for j in range(image1.shape[0]):
                binary_image_1 = np.where(image1[j, :, :] > 0, 255, 0).astype(np.uint8)
                binary_image_2 = np.where(image2[j, :, :] > 0, 255, 0).astype(np.uint8)
                thresh1 = cv2.threshold(binary_image_1, 128, 255, cv2.THRESH_BINARY)[1]
                thresh2 = cv2.threshold(binary_image_2, 128, 255, cv2.THRESH_BINARY)[1]
                
                dice_score = calculate_dice_score(thresh1, thresh2)
                edges1 = edge_detect(binary_image_1)
                edges2 = edge_detect(binary_image_2)
                points1 = np.column_stack(np.where(edges1 > 0))
                points2 = np.column_stack(np.where(edges2 > 0))
                distance = calculate_frechet_distance(points1, points2)
                similarity = convert_distance_to_similarity(distance, patch_size)
                confidence_score_channel.append(dice_score * similarity)
            
            confidence_score = np.mean(confidence_score_channel)
            confidence_score_list.append(confidence_score)
            all_confidence_scores.append(confidence_score)
            all_indices.append((i, iter_num))

        X = np.array(confidence_score_list).reshape(-1, 1)
        kmeans = KMeans(n_clusters=3, random_state=0)
        kmeans.fit(X)
        centers = np.sort(kmeans.cluster_centers_.flatten())
        boundaries = [(centers[k] + centers[k + 1]) / 2 for k in range(len(centers) - 1)]
        soft_threshold = max(boundaries[1], 1.0 - boundaries[0])

        retained = []
        discarded = []
        for iter_num in range(len(u_domain_datasets[i + 1])):
            if confidence_score_list[iter_num] < soft_threshold:
                discarded.append((i, iter_num))
                pseudo_label[i][iter_num].fill_(-100)
            else:
                retained.append((i, iter_num))

    annotate_per_domain = budget // domain_num
    annotated = []
    for i in range(domain_num):
        domain_indices = [idx for idx in all_indices if idx[0] == i]
        domain_confidence_scores = [all_confidence_scores[all_indices.index(idx)] for idx in domain_indices]
        min_indices = np.argsort(domain_confidence_scores)[:annotate_per_domain]
        for idx in min_indices:
            data_idx = domain_indices[idx][1]
            annotated.append((i, data_idx))

    return retained, discarded, annotated
    