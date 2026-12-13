// Standalone OpenCV 4 replay of the TUM-VI board observations.
#include <opencv2/calib3d.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    std::ifstream in(argc > 1 ? argv[1] : "observations.txt");
    int width, height, views;
    if (!(in >> width >> height >> views) || views != 55) {
        std::cerr << "Expected the 55-view observations.txt file\n";
        return 2;
    }
    cv::Mat K(3, 3, CV_64F), D(4, 1, CV_64F);
    for (int j = 0; j < 9; ++j) in >> K.ptr<double>()[j];
    for (int j = 0; j < 4; ++j) in >> D.ptr<double>()[j];

    std::vector<cv::Mat> board(views), pixels(views);
    for (int i = 0; i < views; ++i) {
        int n;
        if (!(in >> n) || n < 6 || n > 144) return 3;
        board[i].create(1, n, CV_64FC3);
        pixels[i].create(1, n, CV_64FC2);
        for (int j = 0; j < n; ++j) {
            auto& p = board[i].at<cv::Vec3d>(0, j);
            auto& q = pixels[i].at<cv::Vec2d>(0, j);
            if (!(in >> p[0] >> p[1] >> p[2] >> q[0] >> q[1])) return 4;
        }
    }

    namespace fish = cv::fisheye;
    const int common = fish::CALIB_CHECK_COND | fish::CALIB_FIX_SKEW |
                       fish::CALIB_RECOMPUTE_EXTRINSIC;
    std::cout << cv::getVersionString() << " " << views << " views\n";
    // First fit only the cubic distortion term, without an external guess.
    cv::Mat stageK, stageD;
    const cv::TermCriteria full(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 100, 1e-9);
    const int restricted = common | fish::CALIB_FIX_K2 | fish::CALIB_FIX_K3 | fish::CALIB_FIX_K4;
    std::vector<cv::Mat> rv, tv;
    try {
        double first = fish::calibrate(board, pixels, {width, height}, stageK, stageD,
                                       rv, tv, restricted, full);
        std::cout << std::setprecision(12) << "OpenCV stage 1 RMS " << first << "\n";
        for (bool skew : {false, true}) {
            cv::Mat k = stageK.clone(), d = stageD.clone();
            int flags = common | fish::CALIB_USE_INTRINSIC_GUESS;
            if (skew) flags &= ~fish::CALIB_FIX_SKEW;
            rv.clear();
            tv.clear();
            double rms = fish::calibrate(board, pixels, {width, height}, k, d,
                                         rv, tv, flags, full);
            std::cout << (skew ? "Free" : "Fixed") << " skew RMS " << rms << "\n";
        }
    } catch (const cv::Exception& e) {
        std::cerr << "Staged calibration failed: " << e.err << "\n";
        return 5;
    }
    std::cout << "seed updates result\n";
    for (int seed : {0, 1}) {
        for (int count : {0, 1, 100}) {
            cv::Mat k = seed ? K.clone() : cv::Mat();
            cv::Mat d = seed ? D.clone() : cv::Mat();
            std::vector<cv::Mat> rotations, translations;
            int flags = common | (seed ? fish::CALIB_USE_INTRINSIC_GUESS : 0);
            cv::TermCriteria stop(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, count, 1e-9);
            std::cout << seed << " " << count << " ";
            try {
                double rms = fish::calibrate(board, pixels, {width, height}, k, d,
                                             rotations, translations, flags, stop);
                std::cout << std::setprecision(12) << rms << " fx " << k.at<double>(0, 0) << "\n";
            } catch (const cv::Exception& e) {
                std::cout << e.func << " " << e.err << "\n";
            }
        }
    }
}
