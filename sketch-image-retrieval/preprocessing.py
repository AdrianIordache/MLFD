import os
import glob
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from IPython.display import display
from sklearn.preprocessing import LabelEncoder

def folder_prep(base_path):
	labels, paths = [], []
	for folder_path in glob.glob(base_path + "*"):
		label = folder_path.split("/")[-1]
		for file_path in glob.glob(folder_path + "/*"):
			paths.append(file_path)
			labels.append(label)

	return paths, labels

def get_metadata():
	with open('../datasets/SketchyDatabase/info/testset.txt', 'r') as file:
		test_samples = file.readlines()
		test_samples = [line.strip() for line in test_samples]

	with open('../datasets/SketchyDatabase/info/invalid-ambiguous.txt', 'r') as file:
		ambiguous = file.readlines()
		ambiguous = [line.strip() for line in ambiguous]

	with open('../datasets/SketchyDatabase/info/invalid-context.txt', 'r') as file:
		context = file.readlines()
		context = [line.strip() for line in context]

	with open('../datasets/SketchyDatabase/info/invalid-pose.txt', 'r') as file:
		pose = file.readlines()
		pose = [line.strip() for line in pose]

	with open('../datasets/SketchyDatabase/info/invalid-error.txt', 'r') as file:
		error = file.readlines()
		error = [line.strip() for line in error]

	return test_samples, ambiguous, context, pose, error


if __name__ == "__main__":
	PATH_TO_IMAGES   = "../datasets/SketchyDatabase/256x256/photo/tx_000000000000/" # "../datasets/QuickDraw-Extended/images/"
	PATH_TO_SKETCHES = "../datasets/SketchyDatabase/256x256/sketch/tx_000000000000/" # "../datasets/QuickDraw-Extended/sketches/"

	test_samples, ambiguous, context, pose, error = get_metadata()
	test_samples = [t.split(".")[0] for t in test_samples]

	le     = LabelEncoder()
	images = pd.DataFrame()

	image_paths, image_labels, image_tests = [], [], []
	for folder_path in glob.glob(PATH_TO_IMAGES + "*"):
		label = folder_path.split("/")[-1]
		for file_path in glob.glob(folder_path + "/*"):
			filename = file_path.split("/")[-1].split(".")[0]
			test_key = f"{label}/{filename}"
			is_test = 1 if test_key in test_samples else 0

			image_paths.append(file_path)
			image_labels.append(label)
			image_tests.append(is_test)

	images["path"]    = image_paths 
	images["label"]   = image_labels
	images["class"]   = le.fit_transform(image_labels)
	images["is_test"] = image_tests

	images = images.sample(frac = 1, random_state = 42).reset_index(drop = True)
	display(images)

	images.to_csv("../datasets/SketchyDatabase/images.csv", index = False)

	sketches = pd.DataFrame()
	skt_labels, skt_paths = [], []
	skt_tests, skt_ambiguous, skt_context, skt_pose, skt_error = [], [], [], [], []
	for folder_path in glob.glob(PATH_TO_SKETCHES + "*"):
		label = folder_path.split("/")[-1]
		for file_path in glob.glob(folder_path + "/*"):
			filename = file_path.split("/")[-1].split(".")[0]
			test_key = f"{label}/{filename.split('-')[0]}"
			
			is_test      = 1 if test_key in test_samples else 0
			is_ambiguous = 1 if filename in ambiguous    else 0
			is_context   = 1 if filename in context      else 0
			is_pose      = 1 if filename in pose         else 0
			is_error     = 1 if filename in error        else 0

			skt_tests.append(is_test)
			skt_ambiguous.append(is_ambiguous)
			skt_context.append(is_context)
			skt_pose.append(is_pose)
			skt_error.append(is_error)
			
			skt_paths.append(file_path)
			skt_labels.append(label)

	sketches["path"]    = skt_paths 
	sketches["label"]   = skt_labels
	sketches["class"]   = le.transform(skt_labels)
	sketches["is_test"] = skt_tests

	sketches["is_ambiguous"] = skt_ambiguous
	sketches["is_context"]   = skt_context
	sketches["is_pose"]      = skt_pose
	sketches["is_error"]     = skt_error

	sketches = sketches.sample(frac = 1, random_state = 42).reset_index(drop = True)
	display(sketches)

	sketches.to_csv("../datasets/SketchyDatabase/sketches.csv", index = False)
