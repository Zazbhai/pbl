import os
import cv2 as cv

def dataset_loader(path):
    images = []
    labels = []
    file_list = sorted(os.listdir(path))
    name_index = {name: idx for idx, name in enumerate(file_list)}

    for name in file_list:
        actual_path = os.path.join(path, name)
        for img in os.listdir(actual_path):
            img_path = os.path.join(actual_path, img)
            img_array = cv.imread(img_path)
            if img_array is not None:  # Only append valid images
                images.append(img_array)
                labels.append(name_index[name])
            else:
                print(f"Warning: Could not read image {img_path}")
    return images, labels, file_list

if __name__ == "__main__":
    path = r"C:\Users\zgarm\OneDrive\Desktop\SIH\augmented_cattle"
    images, labels, class_names = dataset_loader(path)
    idx = 6
    if len(images) > idx and images[idx] is not None:
        cv.imshow("Images", images[idx])
        print(class_names[labels[idx]])
        cv.waitKey(0)
        cv.destroyAllWindows()
        print(class_names)
    else:
        print(f"Image at index {idx} is not available.")


