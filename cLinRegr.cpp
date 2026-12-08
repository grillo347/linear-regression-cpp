/* 
C++ function by least-squares linear regression with two variables.
By: Esteban Alfaro
July 2026
*/

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <Eigen/Dense>
#include <cmath>
#include <tuple>
//#include <numeric>

using namespace std;
using namespace Eigen;

/* ClinReg: C++ function for linear regression by least squares via statistics and two variables.
input: X and Y variables. Return the slope (m), y-intercept (b), and determination coefficient (rs) for the fittest line
*/

tuple<double, double, double> ClinRegr(const vector<double> &X, const vector<double> &Y)
{
  //convert to Eigen vectors
  int lim = X.size();
  VectorXd x(lim);
  VectorXd y(lim);

  for (int i=0; i<lim; i++){
    x(i) = X[i];
    y(i) = Y[i];
  }

  double sum_num_pend = 0;
  double sum_den_pend = 0;
  double sum_y_sq = 0;
  double sum_xy = 0;
  double sumy = y.sum();
  double meanx = x.mean();
  double meany = y.mean();
  
  for (int i = 0; i < lim; i++){
    sum_num_pend = ((x(i) - meanx) * (y(i) - meany)) + sum_num_pend;
    sum_den_pend = pow((x(i) - meanx), 2) + sum_den_pend;
    sum_y_sq = pow(y(i), 2) + sum_y_sq;
    sum_xy = (x(i) * y(i)) + sum_xy;
  }
  
  double m = sum_num_pend / sum_den_pend; //slope (pend)
  double b = meany - (m * meanx); // y-intercept (inter), 
  double sse = sum_y_sq - (b * sumy) - (m * sum_xy); //squared residuals sum (sse),
  double sst = sum_y_sq - (pow(sumy, 2) / lim);	//total variation (sst)
  double rs = 1 - (sse / sst);     // determination coefficient (r2)

  return make_tuple(m, b, rs);
}

// -------- main -----------
int main()
{
  // Load data file .dat
  string archivo = "file.dat";

  ifstream in(archivo);
  if (!in.is_open()){
    cout << "Error opening file\n";
    return 1;
  }

  // Read data data
  vector<vector<double>> temp;
  string linea;

  while (getline(in, linea))
    {
      if (linea.empty()) continue;

      stringstream ss(linea);
      vector<double> fila;
      double valor;

      while (ss >> valor)
	fila.push_back(valor);

      if (!fila.empty())
	temp.push_back(fila);
    }

  in.close();

  if (temp.empty()){
    cout << "Empty file\n";
    return 1;
  }
  
  // Create x and y vectors  
  int filas = temp.size();

  vector<double> xx; // x-variable
  vector<double> yy; // y-variable
  for (int i = 0; i < filas; i++){
    xx.push_back(temp[i][0]); 
    yy.push_back(temp[i][1]);
    }

  // Run
  auto [slope, inter, rsq] =  ClinRegr(xx, yy);

  cout << slope << endl; // slope
  cout << inter << endl; // y-intercept
  cout << rsq << endl; // determination coefficient
    
}
