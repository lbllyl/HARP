def APS(local_learner, global_learner, u_domain_datasets, domain_num, budget):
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
    