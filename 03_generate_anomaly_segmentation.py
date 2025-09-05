import pandas as pd
import os, glob
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
import h5py
import geojson
from shapely.geometry import box, MultiPolygon,Polygon,mapping
from shapely.ops import unary_union
import numpy as np
import matplotlib.pyplot as plt
from pdb import set_trace


result_folder = '/SFS/project/kw/IDA/Lin/TG_GATES/multi-modal/processed/liver/AD/fd_test_GraphTox/'
# Read prediction
csv_data = pd.read_csv('/SFS/project/kw/IDA/Lin/TG_GATES/multi-modal/processed/liver/AD/fd_test_GraphTox/loss_summary.csv')
csv_slide_id = csv_data['slide_id'].tolist()
csv_slide_id = [str(s) for s in csv_slide_id]
csv_data['slide_id'] = csv_slide_id
# Read labels
excel_data = pd.read_excel('/SFS/project/kw/IDA/Lin/TG_GATES/multi-modal/raw/open-tggates-anomalydetectiondata.xlsx')

TG_GATE_file_list = excel_data['TG GATES File Location'].tolist()
file_names = [f.split('/')[-1].split('.s')[0] for f in TG_GATE_file_list]
ground_truth = excel_data['FINDING_TYPE'].tolist()

excel_data['slide_id'] = file_names
# Convert ground_truth to binary labels
binary_labels = [1 if finding == 'Necrosis' else 0 for finding in ground_truth]
excel_data['anomaly_label'] = binary_labels


# Merge csv_data and excel_data on the 'slide_id' column
merged_data = pd.merge(csv_data, excel_data, on='slide_id', how='inner')


# Write the DataFrame with 'slide_id', 'max_loss', and 'anomaly_label' to a CSV file
output_csv_path = os.path.join(result_folder, 'result_data.csv')
merged_data[['slide_id', 'max_loss', 'anomaly_label']].to_csv(output_csv_path, index=False)
# Calculate AUC using 'max_loss' and 'anomaly_label'
auc = roc_auc_score(merged_data['anomaly_label'], merged_data['max_loss'])
print(f"AUC: {auc}")

# Calculate the ROC curve
fpr, tpr, thresholds = roc_curve(merged_data['anomaly_label'], merged_data['max_loss'])
# Plot the ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.2f})', color='blue')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')

# Save the ROC curve plot to a file
roc_plot_path = os.path.join(result_folder, 'roc_curve.png')
plt.savefig(roc_plot_path)
plt.close()

# Find the optimal threshold (Youden's J statistic)
j_scores = tpr - fpr
optimal_idx = j_scores.argmax()
optimal_threshold = thresholds[optimal_idx]

print(f"Optimal Threshold: {optimal_threshold}")

prediction_file_list = glob.glob(os.path.join(result_folder,'*.h5'))

# Collect the number of anomaly patches for each slide
anomaly_counts = []
labels = []

for f in prediction_file_list:
    # Extract the file name without extension and match with 'slide_id' to get anomaly label
    file_name = os.path.basename(f).split('_graph')[0]
    label = merged_data.loc[merged_data['slide_id'] == file_name, 'anomaly_label'].tolist()
    with h5py.File(f, 'r') as h5_file:
        loss = h5_file['graph_loss'][:]  # Replace 'dataset_name' with the actual dataset name in the .h5 file
        loss_max = np.max(loss,axis=1)
        loc = h5_file['loc'][:]
        
        # Identify indices where loss exceeds the optimal threshold
        anomaly_indices = loss_max > 0.4
        # set_trace()
        # Find corresponding locations in loc
        anomaly_locations = loc[anomaly_indices]
        print(f'slide {file_name} with label {label} identify {len(anomaly_locations)} abnormal patches.')

        # Append the count of anomalies and the label
        anomaly_counts.append(len(anomaly_locations))
        labels.append(label[0] if label else 0)
        # Convert anomaly locations to polygons
        patch_size = 2048 # map 5x to 40x 
        polygons = []
        for row, col in anomaly_locations:
            x_min = row 
            y_min = col
            x_max = x_min + patch_size
            y_max = y_min + patch_size
            polygons.append(Polygon([(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]))

        # Merge connected polygons
        merged_polygons = unary_union(polygons)
      
        # Convert merged polygons to GeoJSON format
        geojson_features = []
        if isinstance(merged_polygons, Polygon):
            polygons = merged_polygons
            geojson_features.append(geojson.Feature(geometry=mapping(polygons)))
        elif isinstance(merged_polygons, MultiPolygon):
            for poly in merged_polygons:
 
                geojson_features.append(geojson.Feature(geometry=mapping(poly)))
                
        # else:
        #     polygons = []
    
        # if merged_polygons.geom_type == 'Polygon':
        #     geojson_features.append(geojson.Feature(geometry=geojson.mapping(merged_polygons)))
        # elif merged_polygons.geom_type == 'MultiPolygon':
        #     for poly in merged_polygons:
        #         geojson_features.append(geojson.Feature(geometry=geojson.mapping(poly)))

        geojson_data = geojson.FeatureCollection(geojson_features)

        # Save to a GeoJSON file
        output_file = os.path.join(result_folder, os.path.basename(f).replace('.h5', '_anomalies.geojson'))
        with open(output_file, 'w') as geojson_file:
            geojson.dump(geojson_data, geojson_file)


    

    # Create a DataFrame for plotting
    plot_data = pd.DataFrame({'Label': labels, 'Anomaly Count': anomaly_counts})

    # Create a boxplot
    plt.figure(figsize=(8, 6))
    plot_data.boxplot(by='Label', column='Anomaly Count', grid=False)
    plt.title('Boxplot of Anomaly Patches by Label')
    plt.suptitle('')
    plt.xlabel('Label')
    plt.ylabel('Number of Anomaly Patches')
    # Save the plot to a file
    plot_output_path = os.path.join(result_folder, 'anomaly_patches_boxplot.png')
    plt.savefig(plot_output_path)
    plt.close()