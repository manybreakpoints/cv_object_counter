import matplotlib.pyplot as plt
from eval_algos import load_data


if __name__ == "__main__":
    X, y = load_data(25)
    plt.figure(figsize=(10,10))
    for i, (image, label) in enumerate(zip(X,y)):
        plt.subplot(5,5,i+1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(image, cmap="gray")
        plt.xlabel(str(label))
    plt.savefig("plots/image_examples")
    plt.close('all')
