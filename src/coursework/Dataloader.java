package coursework;

import java.io.File;
import java.io.IOException;
import java.util.Scanner;

//------------------------------ Loads all data from both CSV files ------------------------------
public class Dataloader {
	// Paths to the data set files
	public static final File DATA_SET_FILE_PATH_1 = new File("datasets/dataSet1.csv");
	public static final File DATA_SET_FILE_PATH_2 = new File("datasets/dataSet2.csv");

 private final int dataSetDepth;
 private final int dataSetLength;

 public Dataloader(int dataSetDepth, int dataSetLength) {
     this.dataSetDepth = dataSetDepth;
     this.dataSetLength = dataSetLength;
 }
	
	public void initDataSet(int[][] dataSet, int[] results, File path) throws IOException {
		try (Scanner scanner = new Scanner(path)) {
			scanner.useDelimiter("[,\\r\\n]+"); // regex to catch any comma's or newlines or tabs
			
			// read in the first 64 digits into the DataSet array
			for (int depth = 0; depth < dataSetDepth; depth++) {
				for (int length = 0; length < dataSetLength; length++) {
					if (scanner.hasNextInt()) {
						dataSet[depth][length] = scanner.nextInt();
					} else {
						System.out.println("Error: missing / invalid data at depth " + depth + ", length " + length);
					}
				}
				
				// After that is done, the 65 digit is read into the results array
				if (scanner.hasNextInt()) {
					results[depth] = scanner.nextInt();
				} else {
	                System.out.println("Error: missing / invalid data at depth " + depth);
	            }
			}
			scanner.close();
		}
	}
}