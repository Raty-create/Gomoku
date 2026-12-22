#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

// winsock.h가 포함되는 것을 막고 winsock2.h만 사용하게 함
#ifndef _WINSOCKAPI_
#define _WINSOCKAPI_
#endif

// inet_addr 관련 경고 끄기
#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")

#include <cmath>
#include <algorithm>
#include <vector>
#include <chrono>
#include <utility>
#include <cstdlib>
#include <cstring>

#ifndef NOMINMAX
#define NOMINMAX
#endif


// 오목판 크기 (19x19)
#define BOARD_SIZE_2023184011 19

// 보드 상태 정의
// 0: 빈 공간, 1: 흑돌, 2: 백돌
int board_2023184011[BOARD_SIZE_2023184011][BOARD_SIZE_2023184011] = { 0 };

// 전역 보드 및 상태
static int last_stone_count_2023184011 = 0;

// 고속 Zobrist Hashing 및 TT
static unsigned long long zobrist_table_2023184011[19][19][3];
static unsigned long long current_hash_2023184011 = 0;

// 소켓 통신을 이용한 AI 서버 연결
static SOCKET g_server_socket_2023184011 = INVALID_SOCKET;

static bool ConnectToServer_2023184011() {
    if (g_server_socket_2023184011 != INVALID_SOCKET) return true;

    WSADATA wsaData;
    WSAStartup(MAKEWORD(2, 2), &wsaData);
    g_server_socket_2023184011 = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);

    // 타임아웃을 매우 짧게 설정 (서버가 응답 없으면 바로 포기)
    DWORD timeout = 100; // 100ms
    setsockopt(g_server_socket_2023184011, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout, sizeof(timeout));
    setsockopt(g_server_socket_2023184011, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeout, sizeof(timeout));

    sockaddr_in server;
    server.sin_family = AF_INET;
    server.sin_port = htons(65432);
    server.sin_addr.s_addr = inet_addr("127.0.0.1");

    if (connect(g_server_socket_2023184011, (sockaddr*)&server, sizeof(server)) == SOCKET_ERROR) {
        closesocket(g_server_socket_2023184011);
        g_server_socket_2023184011 = INVALID_SOCKET;
        return false;
    }
    return true;
}

static int GetMoveFromServer_2023184011(int player) {
    if (!ConnectToServer_2023184011()) return -1;

    char buffer[362];
    for (int i = 0; i < 19; ++i) for (int j = 0; j < 19; ++j) buffer[i * 19 + j] = (char)board_2023184011[i][j];
    buffer[361] = (char)player;

    if (send(g_server_socket_2023184011, buffer, 362, 0) == SOCKET_ERROR) {
        closesocket(g_server_socket_2023184011);
        g_server_socket_2023184011 = INVALID_SOCKET;
        return -1;
    }

    char res[2];
    if (recv(g_server_socket_2023184011, res, 2, 0) <= 0) {
        closesocket(g_server_socket_2023184011);
        g_server_socket_2023184011 = INVALID_SOCKET;
        return -1;
    }

    return (unsigned char)res[0] | ((unsigned char)res[1] << 8);
}


struct TTEntry_2023184011 {
    unsigned long long hash;
    int depth;
    int score;
    int flag; // 0: exact, 1: alpha, 2: beta
};
#define TT_SIZE_2023184011 (1 << 20)
static TTEntry_2023184011* tt_2023184011 = nullptr;

static int dx_2023184011[4] = { 1, 0, 1, 1 };
static int dy_2023184011[4] = { 0, 1, 1, -1 };

static void init_engine_2023184011() {
    if (tt_2023184011 != nullptr) return;
    tt_2023184011 = new TTEntry_2023184011[TT_SIZE_2023184011];
    memset(tt_2023184011, 0, sizeof(TTEntry_2023184011) * TT_SIZE_2023184011);
    unsigned int seed = 2023184011;
    for (int i = 0; i < 19; i++)
        for (int j = 0; j < 19; j++)
            for (int k = 0; k < 3; k++) {
                seed = seed * 1103515245 + 12345;
                zobrist_table_2023184011[i][j][k] = ((unsigned long long)seed << 32) | (seed ^ 0x55555555);
            }
}

static bool isValid_2023184011(int x, int y) {
    return x >= 0 && x < 19 && y >= 0 && y < 19;
}

static int countStones_2023184011(int x, int y, int d, int color) {
    int count = 1;
    int nx = x + dx_2023184011[d], ny = y + dy_2023184011[d];
    while (isValid_2023184011(nx, ny) && board_2023184011[nx][ny] == color) {
        count++; nx += dx_2023184011[d]; ny += dy_2023184011[d];
    }
    nx = x - dx_2023184011[d]; ny = y - dy_2023184011[d];
    while (isValid_2023184011(nx, ny) && board_2023184011[nx][ny] == color) {
        count++; nx -= dx_2023184011[d]; ny -= dy_2023184011[d];
    }
    return count;
}

static bool isForbidden_2023184011(int x, int y, int color) {
    if (color != 1) return false;
    for (int d = 0; d < 4; d++) if (countStones_2023184011(x, y, d, 1) > 5) return true;
    for (int d = 0; d < 4; d++) if (countStones_2023184011(x, y, d, 1) == 5) return false;
    int f = 0, t = 0;
    int old = board_2023184011[x][y]; board_2023184011[x][y] = 1;
    for (int d = 0; d < 4; d++) {
        bool isF = false, isT = false;
        for (int s = -4; s <= 0; s++) {
            int m = 0, e = 0, ex = -1, ey = -1; bool b = false;
            for (int i = 0; i < 5; i++) {
                int nx = x + dx_2023184011[d] * (s + i), ny = y + dy_2023184011[d] * (s + i);
                if (!isValid_2023184011(nx, ny) || board_2023184011[nx][ny] == 2) { b = true; break; }
                if (board_2023184011[nx][ny] == 1) m++; else { e++; ex = nx; ey = ny; }
            }
            if (!b && m == 4 && e == 1 && countStones_2023184011(ex, ey, d, 1) == 5) isF = true;
        }
        for (int s = -5; s <= 0; s++) {
            int m = 0, e = 0; bool b = false;
            for (int i = 0; i < 6; i++) {
                int nx = x + dx_2023184011[d] * (s + i), ny = y + dy_2023184011[d] * (s + i);
                if (!isValid_2023184011(nx, ny) || board_2023184011[nx][ny] == 2) { b = true; break; }
                if (board_2023184011[nx][ny] == 1) m++; else e++;
            }
            if (!b && m == 3 && e == 3) {
                int x0 = x + dx_2023184011[d] * s, y0 = y + dy_2023184011[d] * s;
                int x5 = x + dx_2023184011[d] * (s + 5), y5 = y + dy_2023184011[d] * (s + 5);
                if (board_2023184011[x0][y0] == 0 && board_2023184011[x5][y5] == 0) isT = true;
            }
        }
        if (isF) f++; if (isT) t++;
    }
    board_2023184011[x][y] = old;
    return (f >= 2 || t >= 2);
}

static std::pair<int, int> getVCFResponse_2023184011(int x, int y, int color) {
    int old = board_2023184011[x][y]; board_2023184011[x][y] = color;
    for (int d = 0; d < 4; d++) {
        for (int s = -4; s <= 0; s++) {
            int m = 0, ex = -1, ey = -1; bool b = false;
            for (int i = 0; i < 5; i++) {
                int nx = x + dx_2023184011[d] * (s + i), ny = y + dy_2023184011[d] * (s + i);
                if (!isValid_2023184011(nx, ny) || board_2023184011[nx][ny] == ((color == 1) ? 2 : 1)) { b = true; break; }
                if (board_2023184011[nx][ny] == color) m++; else { ex = nx; ey = ny; }
            }
            if (!b && m == 4 && ex != -1) {
                if (color == 2 || countStones_2023184011(ex, ey, d, 1) == 5) { board_2023184011[x][y] = old; return std::make_pair(ex, ey); }
            }
        }
    }
    board_2023184011[x][y] = old; return std::make_pair(-1, -1);
}

static bool findVCF_2023184011(int color, int depth, int* rx, int* ry, std::chrono::steady_clock::time_point start) {
    if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() > 440 || depth <= 0) return false;
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) {
        if (board_2023184011[i][j] == 0) {
            if (color == 1 && isForbidden_2023184011(i, j, 1)) continue;
            for (int d = 0; d < 4; d++) if (countStones_2023184011(i, j, d, color) == 5) { if (rx) *rx = i; if (ry) *ry = j; return true; }
            std::pair<int, int> resp = getVCFResponse_2023184011(i, j, color);
            if (resp.first != -1) {
                board_2023184011[i][j] = color; int o_opp = board_2023184011[resp.first][resp.second];
                board_2023184011[resp.first][resp.second] = (color == 1) ? 2 : 1;
                bool ok = findVCF_2023184011(color, depth - 1, nullptr, nullptr, start);
                board_2023184011[resp.first][resp.second] = o_opp; board_2023184011[i][j] = 0;
                if (ok) { if (rx) *rx = i; if (ry) *ry = j; return true; }
            }
        }
    }
    return false;
}

static bool isNearStone_2023184011(int x, int y) {
    for (int i = x - 2; i <= x + 2; i++)
        for (int j = y - 2; j <= y + 2; j++)
            if (isValid_2023184011(i, j) && board_2023184011[i][j] != 0) return true;
    return false;
}

static int getPatternScore_2023184011(int x, int y, int d, int color) {
    int maxP = 0; int opp = (color == 1) ? 2 : 1;
    int old = board_2023184011[x][y]; board_2023184011[x][y] = color;
    for (int s = -5; s <= 0; s++) {
        int m = 0, e = 0, oc = 0; bool out = false;
        for (int i = 0; i < 6; i++) {
            int nx = x + dx_2023184011[d] * (s + i), ny = y + dy_2023184011[d] * (s + i);
            if (!isValid_2023184011(nx, ny)) { out = true; break; }
            if (board_2023184011[nx][ny] == color) m++; else if (board_2023184011[nx][ny] == 0) e++; else oc++;
        }
        if (!out && oc == 0) {
            if (m == 5) maxP = (std::max)(maxP, 10000000);
            else if (m == 4) {
                int x0 = x + dx_2023184011[d] * s, y0 = y + dy_2023184011[d] * s;
                int x5 = x + dx_2023184011[d] * (s + 5), y5 = y + dy_2023184011[d] * (s + 5);
                if (isValid_2023184011(x0, y0) && isValid_2023184011(x5, y5) && board_2023184011[x0][y0] == 0 && board_2023184011[x5][y5] == 0) maxP = (std::max)(maxP, 1000000);
                else maxP = (std::max)(maxP, 100000);
            }
            else if (m == 3) {
                int x0 = x + dx_2023184011[d] * s, y0 = y + dy_2023184011[d] * s;
                int x5 = x + dx_2023184011[d] * (s + 5), y5 = y + dy_2023184011[d] * (s + 5);
                if (isValid_2023184011(x0, y0) && isValid_2023184011(x5, y5) && board_2023184011[x0][y0] == 0 && board_2023184011[x5][y5] == 0) maxP = (std::max)(maxP, 50000);
                else maxP = (std::max)(maxP, 5000);
            }
        }
    }
    board_2023184011[x][y] = old; return maxP;
}

static int evaluateBoard_2023184011(int myColor) {
    int total = 0, opp = (myColor == 1) ? 2 : 1;
    for (int d = 0; d < 4; d++) {
        for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) {
            if (board_2023184011[i][j] == myColor) {
                int len = countStones_2023184011(i, j, d, myColor);
                if (len >= 5) total += 10000000;
                else if (len == 4) total += 500000;
                else if (len == 3) total += 50000;
                else if (len == 2) total += 5000;
            }
            else if (board_2023184011[i][j] == opp) {
                int len = countStones_2023184011(i, j, d, opp);
                if (len >= 5) total -= 12000000;
                else if (len == 4) total -= 600000;
                else if (len == 3) total -= 60000;
                else if (len == 2) total -= 6000;
            }
        }
    }
    return total;
}

static int evaluatePosition_2023184011(int x, int y, int color) {
    if (color == 1 && isForbidden_2023184011(x, y, 1)) return -50000000;
    int s = 0, opp = (color == 1) ? 2 : 1;
    float defensive_weight = (color == 1) ? 1.25f : 1.2f; // 흑은 수비적, 백은 공격적
    for (int d = 0; d < 4; d++) {
        s += getPatternScore_2023184011(x, y, d, color);
        s += (int)(getPatternScore_2023184011(x, y, d, opp) * defensive_weight);
    }
    return s + (10 - std::abs(x - 9) - std::abs(y - 9));
}

struct MoveInfo_2023184011 {
    int x, y, score;
    MoveInfo_2023184011(int _x, int _y, int _s) : x(_x), y(_y), score(_s) {}
};

static int minimax_2023184011(int depth, int alpha, int beta, bool isMax, int myColor, std::chrono::steady_clock::time_point start) {
    if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() > 440 || depth == 0)
        return evaluateBoard_2023184011(myColor);
    TTEntry_2023184011& entry = tt_2023184011[current_hash_2023184011 % TT_SIZE_2023184011];
    if (entry.hash == current_hash_2023184011 && entry.depth >= depth) {
        if (entry.flag == 0) return entry.score;
        if (entry.flag == 1 && entry.score <= alpha) return alpha;
        if (entry.flag == 2 && entry.score >= beta) return beta;
    }
    int opp = (myColor == 1) ? 2 : 1, cur = isMax ? myColor : opp;
    std::vector<MoveInfo_2023184011> moves;
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) if (board_2023184011[i][j] == 0 && isNearStone_2023184011(i, j)) {
        int s = evaluatePosition_2023184011(i, j, cur);
        if (cur == 1 && s < -10000000) continue;
        moves.push_back(MoveInfo_2023184011(i, j, s));
    }
    if (moves.empty()) return evaluateBoard_2023184011(myColor);
    // [최적화] 점수가 높은 수를 먼저 탐색
    std::sort(moves.begin(), moves.end(), [](const MoveInfo_2023184011& a, const MoveInfo_2023184011& b) { return a.score > b.score; });
    int bestV = isMax ? -2100000000 : 2100000000;
    int limit = (depth >= 2) ? 10 : (int)moves.size();
    for (int i = 0; i < (std::min)((int)moves.size(), limit); i++) {
        int r = moves[i].x, c = moves[i].y; board_2023184011[r][c] = cur; current_hash_2023184011 ^= zobrist_table_2023184011[r][c][cur];
        int v = minimax_2023184011(depth - 1, alpha, beta, !isMax, myColor, start);
        current_hash_2023184011 ^= zobrist_table_2023184011[r][c][cur]; board_2023184011[r][c] = 0;
        if (isMax) { bestV = (std::max)(bestV, v); alpha = (std::max)(alpha, v); }
        else { bestV = (std::min)(bestV, v); beta = (std::min)(beta, v); }
        if (beta <= alpha) break;
    }
    entry.hash = current_hash_2023184011; entry.depth = depth; entry.score = bestV;
    entry.flag = (bestV <= alpha) ? 1 : (bestV >= beta ? 2 : 0);
    return bestV;
}

static bool createsOpen4_2023184011(int x, int y, int color) {
    int old = board_2023184011[x][y]; board_2023184011[x][y] = color;
    bool found = false;
    for (int d = 0; d < 4; d++) {
        int count = 1;
        int rx = x + dx_2023184011[d], ry = y + dy_2023184011[d];
        while (isValid_2023184011(rx, ry) && board_2023184011[rx][ry] == color) { count++; rx += dx_2023184011[d]; ry += dy_2023184011[d]; }
        int ex1 = rx, ey1 = ry;
        rx = x - dx_2023184011[d]; ry = y - dy_2023184011[d];
        while (isValid_2023184011(rx, ry) && board_2023184011[rx][ry] == color) { count++; rx -= dx_2023184011[d]; ry -= dy_2023184011[d]; }
        int ex2 = rx, ey2 = ry;
        if (count == 4) {
            if (isValid_2023184011(ex1, ey1) && board_2023184011[ex1][ey1] == 0 &&
                isValid_2023184011(ex2, ey2) && board_2023184011[ex2][ey2] == 0) {
                found = true; break;
            }
        }
    }
    board_2023184011[x][y] = old;
    return found;
}

void SmartAttack_2023184011(int* x, int* y, int myColor) {
    auto start = std::chrono::steady_clock::now(); init_engine_2023184011();
    int stones = 0; current_hash_2023184011 = 0;
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) if (board_2023184011[i][j] != 0) {
        stones++; current_hash_2023184011 ^= zobrist_table_2023184011[i][j][board_2023184011[i][j]];
    }
    if (stones < last_stone_count_2023184011) {
        for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++)
            board_2023184011[i][j] = 0; stones = 0; current_hash_2023184011 = 0;
    }
    if (stones == 0) {
        *x = 9; *y = 9; board_2023184011[9][9] = myColor; last_stone_count_2023184011 = 1; return;
    }
    int opp = (myColor == 1) ? 2 : 1;

    // 1. 공격: 5목 완성
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) if (board_2023184011[i][j] == 0) {
        if (myColor == 1 && isForbidden_2023184011(i, j, 1)) continue;
        for (int d = 0; d < 4; d++) if (countStones_2023184011(i, j, d, myColor) == 5) {
            *x = i; *y = j;
            board_2023184011[i][j] = myColor; last_stone_count_2023184011 = stones + 1; return;
        }
    }

    // 2. 방어: 상대방 5목 저지
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) if (board_2023184011[i][j] == 0) {
        for (int d = 0; d < 4; d++) if (countStones_2023184011(i, j, d, opp) == 5) {
            *x = i; *y = j;
            board_2023184011[i][j] = myColor; last_stone_count_2023184011 = stones + 1; return;
        }
    }

    // 3. 방어: 상대방 열린 3 저지
    std::vector<std::pair<int, int>> open3Blocks;
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) if (board_2023184011[i][j] == 0) {
        if (myColor == 1 && isForbidden_2023184011(i, j, 1)) continue;
        if (createsOpen4_2023184011(i, j, opp)) open3Blocks.push_back({ i, j });
    }
    if (!open3Blocks.empty()) {
        int bestX = open3Blocks[0].first, bestY = open3Blocks[0].second, maxS = -2000000000;
        for (auto& p : open3Blocks) {
            int s = evaluatePosition_2023184011(p.first, p.second, myColor);
            if (s > maxS) { maxS = s; bestX = p.first; bestY = p.second; }
        }
        *x = bestX; *y = bestY; board_2023184011[*x][*y] = myColor; last_stone_count_2023184011 = stones + 1;
        return;
    }

    int vX, vY; if (findVCF_2023184011(myColor, 10, &vX, &vY, start)) {
        *x = vX; *y = vY; board_2023184011[vX][vY]
            = myColor; last_stone_count_2023184011 = stones + 1; return;
    }

    // 딥러닝 추천 기반 수 결정 (강제 적용 모드)
    int nn_move = -1;
    auto now_for_ai = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now_for_ai - start).count() < 250) {
        nn_move = GetMoveFromServer_2023184011(myColor);
    }
    if (nn_move != -1) {
        int x_tmp = nn_move / 19;
        int y_tmp = nn_move % 19;
        // 흑(myColor == 1)인 경우에만 금수 확인
        if (myColor == 1 && isForbidden_2023184011(x_tmp, y_tmp, 1)) {
            nn_move = -1; // 금수이면 추천 수를 무시하고 기본 로직으로 폴백
        }
        else {
            *x = x_tmp;
            *y = y_tmp;
            board_2023184011[*x][*y] = myColor;
            last_stone_count_2023184011 = stones + 1;
            return;
        }
    }

    // 딥러닝 서버 응답 없거나 실패 시 기존 엔진 사용
    std::vector<MoveInfo_2023184011> cand;
    for (int i = 0; i < 19; i++) for (int j = 0; j < 19; j++) if (board_2023184011[i][j] == 0 &&
        isNearStone_2023184011(i, j)) {
        if (myColor == 1 && isForbidden_2023184011(i, j, 1)) continue;
        cand.push_back(MoveInfo_2023184011(i, j, evaluatePosition_2023184011(i, j, myColor)));
    }
    std::sort(cand.begin(), cand.end(), [](const MoveInfo_2023184011& a, const MoveInfo_2023184011& b) { return
        a.score > b.score; });
    int finalX = cand[0].x, finalY = cand[0].y;

    for (int depth = 2; depth <= 12; depth += 2) {
        int bestV = -2100000000, curX = cand[0].x, curY = cand[0].y; bool tO = false;
        for (int i = 0; i < (std::min)((int)cand.size(), 12); i++) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() > 440) {
                tO = true; break;
            }
            int r = cand[i].x, c = cand[i].y; board_2023184011[r][c] = myColor; current_hash_2023184011 ^=
                zobrist_table_2023184011[r][c][myColor];
            int v = -minimax_2023184011(depth - 1, -2100000000, 2100000000, false, opp, start);
            current_hash_2023184011 ^= zobrist_table_2023184011[r][c][myColor]; board_2023184011[r][c] = 0;
            if (v > bestV) { bestV = v; curX = r; curY = c; }
        }
        if (!tO) { finalX = curX; finalY = curY; if (bestV >= 9000000) break; }
        else break;
    }
    *x = finalX; *y = finalY; board_2023184011[finalX][finalY] = myColor; last_stone_count_2023184011 = stones + 1;
}

void BlackAttack_2023184011(int* x, int* y) { SmartAttack_2023184011(x, y, 1); }
void WhiteAttack_2023184011(int* x, int* y) { SmartAttack_2023184011(x, y, 2); }
void BlackDefence_2023184011(int x, int y) { if (isValid_2023184011(x, y)) { board_2023184011[x][y] = 2; last_stone_count_2023184011++; } }
void WhiteDefence_2023184011(int x, int y) { if (isValid_2023184011(x, y)) { board_2023184011[x][y] = 1; last_stone_count_2023184011++; } }
