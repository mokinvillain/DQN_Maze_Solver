#include <sb7.h>
#include <vmath.h>
#include <shader.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include "MazeEnv.h"
#include "DQNAgent.h"
#include "DQNTrainer.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "Model.h"

#include <windows.h>
#include <cstdio>

void AttachDebugConsole()
{
    AllocConsole();
    FILE* fp;
    freopen_s(&fp, "CONOUT$", "w", stdout);
    freopen_s(&fp, "CONOUT$", "w", stderr);
}

class my_application : public sb7::application
{
public:

    GLuint compile_shader(const char* vs_file, const char* fs_file)
    {
        GLuint vertex_shader = sb7::shader::load(vs_file, GL_VERTEX_SHADER);
        GLuint fragment_shader = sb7::shader::load(fs_file, GL_FRAGMENT_SHADER);

        GLuint program = glCreateProgram();
        glAttachShader(program, vertex_shader);
        glAttachShader(program, fragment_shader);
        glLinkProgram(program);

        GLint linked = 0;
        glGetProgramiv(program, GL_LINK_STATUS, &linked);

        if (!linked)
        {
            GLchar log[2048];
            glGetProgramInfoLog(program, 2048, nullptr, log);
            printf("Shader link error:\n%s\n", log);
        }

        glDeleteShader(vertex_shader);
        glDeleteShader(fragment_shader);

        return program;
    }
    void setupUnitCube(Model& m)
    {
        GLfloat positions[] = {
            -1, -1,  1,   1, -1,  1,   1,  1,  1,
            -1, -1,  1,   1,  1,  1,  -1,  1,  1,

             1, -1, -1,  -1, -1, -1,  -1,  1, -1,
             1, -1, -1,  -1,  1, -1,   1,  1, -1,

            -1, -1, -1,  -1, -1,  1,  -1,  1,  1,
            -1, -1, -1,  -1,  1,  1,  -1,  1, -1,

             1, -1,  1,   1, -1, -1,   1,  1, -1,
             1, -1,  1,   1,  1, -1,   1,  1,  1,

            -1,  1,  1,   1,  1,  1,   1,  1, -1,
            -1,  1,  1,   1,  1, -1,  -1,  1, -1,

            -1, -1, -1,   1, -1, -1,   1, -1,  1,
            -1, -1, -1,   1, -1,  1,  -1, -1,  1
        };

        GLfloat normals[] = {
             0,  0,  1,   0,  0,  1,   0,  0,  1,
             0,  0,  1,   0,  0,  1,   0,  0,  1,

             0,  0, -1,   0,  0, -1,   0,  0, -1,
             0,  0, -1,   0,  0, -1,   0,  0, -1,

            -1,  0,  0,  -1,  0,  0,  -1,  0,  0,
            -1,  0,  0,  -1,  0,  0,  -1,  0,  0,

             1,  0,  0,   1,  0,  0,   1,  0,  0,
             1,  0,  0,   1,  0,  0,   1,  0,  0,

             0,  1,  0,   0,  1,  0,   0,  1,  0,
             0,  1,  0,   0,  1,  0,   0,  1,  0,

             0, -1,  0,   0, -1,  0,   0, -1,  0,
             0, -1,  0,   0, -1,  0,   0, -1,  0
        };

        m.init();
        m.setupMesh(36, positions, nullptr, normals);

        m.defaultAmbient = vmath::vec3(0.2f, 0.2f, 0.25f);
        m.defaultDiffuse = vmath::vec3(0.45f, 0.45f, 0.55f);
        m.defaultSpecular = vmath::vec3(0.1f, 0.1f, 0.1f);
        m.shininess = 8.0f;
    }

    std::vector<Wall> createMazeWalls()
    {
        std::vector<Wall> walls;

        walls.push_back({ -5.0f, 5.0f, -5.0f, -4.8f });
        walls.push_back({ -5.0f, 5.0f,  4.8f,  5.0f });
        walls.push_back({ -5.0f, -4.8f, -5.0f, 5.0f });
        walls.push_back({ 4.8f, 5.0f, -5.0f, 5.0f });

        walls.push_back({ -3.0f, 2.0f, -2.0f, -1.8f });
        walls.push_back({ -1.0f, -0.8f, -2.0f, 2.0f });
        walls.push_back({ 1.0f, 3.5f,  1.0f, 1.2f });

        return walls;
    }

    void drawWall(const Wall& w)
    {
        float cx = (w.x_min + w.x_max) * 0.5f;
        float cz = (w.z_min + w.z_max) * 0.5f;

        float sx = (w.x_max - w.x_min) * 0.5f;
        float sy = 0.5f;
        float sz = (w.z_max - w.z_min) * 0.5f;

        vmath::mat4 model =
            vmath::translate(cx, sy, cz) *
            vmath::scale(sx, sy, sz);

        glUniformMatrix4fv(glGetUniformLocation(shader_program, "model"), 1, GL_FALSE, model);
        wallBox.draw(shader_program);
    }

    void drawGoal()
    {
        if (!env) return;

        wallBox.defaultAmbient = vmath::vec3(0.0f, 0.3f, 0.0f);
        wallBox.defaultDiffuse = vmath::vec3(0.1f, 1.0f, 0.2f);
        wallBox.defaultSpecular = vmath::vec3(0.1f, 0.1f, 0.1f);

        vmath::mat4 model =
            vmath::translate(env->goal_x(), 0.25f, env->goal_z()) *
            vmath::scale(0.25f, 0.25f, 0.25f);

        glUniformMatrix4fv(glGetUniformLocation(shader_program, "model"), 1, GL_FALSE, model);
        wallBox.draw(shader_program);

        wallBox.defaultAmbient = vmath::vec3(0.2f, 0.2f, 0.25f);
        wallBox.defaultDiffuse = vmath::vec3(0.45f, 0.45f, 0.55f);
        wallBox.defaultSpecular = vmath::vec3(0.1f, 0.1f, 0.1f);
    }
    void drawCat()
    {
        if (!env) return;

        float catScale = 0.6f;
        float headingOffset = 0.0f;

        vmath::mat4 model =
            vmath::translate(env->cat_x(), 0.0f, env->cat_z()) *
            vmath::rotate(env->heading() + headingOffset, 0.0f, 1.0f, 0.0f) *
            vmath::scale(catScale * catAutoScale) *
            vmath::translate(-catCenter);

        glUniformMatrix4fv(glGetUniformLocation(shader_program, "model"), 1, GL_FALSE, model);
        cat.draw(shader_program);
    }

    float getDeltaTime(double currentTime)
    {
        if (!timeInitialized)
        {
            lastTime = currentTime;
            timeInitialized = true;
            return 0.016f;
        }

        float dt = static_cast<float>(currentTime - lastTime);
        lastTime = currentTime;

        if (dt > 0.1f)
            dt = 0.1f;

        return dt;
    }
    vmath::vec3 getCameraForward()
    {
        float yawRad = vmath::radians(camYaw);
        float pitchRad = vmath::radians(camPitch);

        vmath::vec3 forward;
        forward[0] = cosf(pitchRad) * cosf(yawRad);
        forward[1] = sinf(pitchRad);
        forward[2] = cosf(pitchRad) * sinf(yawRad);

        return vmath::normalize(forward);
    }

    vmath::vec3 getCameraRight()
    {
        vmath::vec3 forward = getCameraForward();
        vmath::vec3 worldUp = vmath::vec3(0.0f, 1.0f, 0.0f);
        return vmath::normalize(vmath::cross(forward, worldUp));
    }

    virtual void onKey(int key,int action)
    {
        vmath::vec3 forward = getCameraForward();
        vmath::vec3 right = getCameraRight();
        vmath::vec3 up = vmath::vec3(0.0f, 1.0f, 0.0f);

        float move = camMoveSpeed;

        if (action == GLFW_PRESS) {
            switch (key) {
            case 'W':
                camPos += forward * move;
                break;
            case 'S':
                camPos -= forward * move;
                break;
            case 'A':
                camPos -= right * move;
                break;
            case 'D':
                camPos += right * move;
                break;
            case 'Q':
                camPos -= up * move;
                break;
            case 'E':
                camPos += up * move;
                break;
            }


        }
        if (camPitch > 89.0f)
            camPitch = 89.0f;

        if (camPitch < -89.0f)
            camPitch = -89.0f;
    }

    virtual void startup()
    {
        shader_program = compile_shader("simple_phong_vs.glsl", "simple_phong_fs.glsl");
        AttachDebugConsole();
        printf("started");
        stbi_set_flip_vertically_on_load(true);

        cat.init();

        if (!cat.loadOBJ("cat.obj"))
        {
            printf("Failed to load cat.obj\n");
        }
        else
        {
            printf("Loaded cat.obj\n");
            printf("positions = %zu\n", cat.vPositions.size());
            printf("texcoords = %zu\n", cat.vTexCoords.size());
            printf("normals   = %zu\n", cat.vNormals.size());

            computeModelNormalize(cat, catCenter, catAutoScale);
        }

        if (!cat.loadDiffuseMap("cat_BaseColor.png"))
        {
            printf("Failed to load cat_BaseColor.png\n");
        }
        else
        {
            printf("Loaded cat_BaseColor.png\n");
        }

        cat.defaultAmbient = vmath::vec3(0.4f, 0.25f, 0.15f);
        cat.defaultDiffuse = vmath::vec3(0.9f, 0.6f, 0.3f);
        cat.defaultSpecular = vmath::vec3(0.2f, 0.2f, 0.2f);
        cat.shininess = 16.0f;
        setupUnitCube(wallBox);

        auto walls = createMazeWalls();

        MazeEnvConfig env_cfg;
        env_cfg.step_size = 0.5f;
        env_cfg.turn_degrees = 90.0f;
        env_cfg.ray_range = 5.0f;
        env_cfg.reward_goal = 1.0f;
        env_cfg.reward_wall_hit = -1.0f;
        env_cfg.reward_approach = 0.05f;
        env_cfg.reward_turn = -0.05f;  
        env_cfg.reward_step = -0.05f; 
        env_cfg.use_approach_reward = true;
        env_cfg.max_steps = 200;

        DQNConfig agent_cfg;
        agent_cfg.state_dim = 8;
        agent_cfg.action_dim = 3;
        agent_cfg.hidden_dim = 64;
        agent_cfg.lr = 1e-4;
        agent_cfg.gamma = 0.99;
        agent_cfg.batch_size = 32;
        agent_cfg.buffer_capacity = 10000;
        agent_cfg.learn_start = 64;
        agent_cfg.eps_start = 1.0f;
        agent_cfg.eps_end = 0.05;
        agent_cfg.eps_decay = 0.99;

        DQNTrainerConfig trainer_cfg;
        trainer_cfg.steps_per_frame = 1;
        trainer_cfg.log_every = 5;
        trainer_cfg.verbose = true;
        trainer_cfg.save_path = "dqn_weights.bin";
        trainer_cfg.save_every = 5;

        float spawn_x = -4.0f;
        float spawn_z = -4.0f;
        float goal_x = 4.0f;
        float goal_z = 4.0f;

        env = new MazeEnv(walls, goal_x, goal_z, spawn_x, spawn_z, env_cfg);
        agent = new DQNAgent(agent_cfg);
        agent->load("dqn_weights.bin");
        trainer = new DQNTrainer(*env, *agent, trainer_cfg);

        glEnable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
    }

    virtual void shutdown()
    {
        agent->save("dqn_weights.bin");

        delete trainer;
        delete agent;
        delete env;

        glDeleteProgram(shader_program);
    }


    virtual void render(double currentTime)
    {
        const GLfloat clearColor[] = { 0.02f, 0.02f, 0.025f, 1.0f };
        glClearBufferfv(GL_COLOR, 0, clearColor);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glViewport(0, 0, info.windowWidth, info.windowHeight);
        glEnable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);

        if (trainer && training)
        {
            trainer->step_frame();
        }
        float dt = getDeltaTime(currentTime);
        vmath::vec3 eye = camPos;
        vmath::vec3 center = camPos + getCameraForward();
        vmath::vec3 up = vmath::vec3(0.0f, 1.0f, 0.0f);

        vmath::mat4 view = vmath::lookat(eye, center, up);

        vmath::mat4 projection = vmath::perspective(
            50.0f,
            static_cast<float>(info.windowWidth) / static_cast<float>(info.windowHeight),
            0.1f,
            1000.0f
        );

        vmath::vec3 lightPos(2.0f, 6.0f, 3.0f);
        vmath::vec3 lightAmbient(0.35f, 0.35f, 0.35f);
        vmath::vec3 lightDiffuse(0.8f, 0.8f, 0.8f);
        vmath::vec3 lightSpecular(1.0f, 1.0f, 1.0f);

        glUseProgram(shader_program);

        glUniformMatrix4fv(glGetUniformLocation(shader_program, "projection"), 1, GL_FALSE, projection);
        glUniformMatrix4fv(glGetUniformLocation(shader_program, "view"), 1, GL_FALSE, view);

        glUniform3fv(glGetUniformLocation(shader_program, "viewPos"), 1, &eye[0]);
        glUniform3fv(glGetUniformLocation(shader_program, "light.position"), 1, &lightPos[0]);
        glUniform3fv(glGetUniformLocation(shader_program, "light.ambient"), 1, &lightAmbient[0]);
        glUniform3fv(glGetUniformLocation(shader_program, "light.diffuse"), 1, &lightDiffuse[0]);
        glUniform3fv(glGetUniformLocation(shader_program, "light.specular"), 1, &lightSpecular[0]);

        if (env)
        {
            wallBox.defaultAmbient = vmath::vec3(0.2f, 0.2f, 0.25f);
            wallBox.defaultDiffuse = vmath::vec3(0.45f, 0.45f, 0.55f);
            wallBox.defaultSpecular = vmath::vec3(0.1f, 0.1f, 0.1f);

            for (const auto& w : env->walls())
            {
                drawWall(w);
            }

            drawGoal();
            drawCat();
        }

    }


    void onResize(int w, int h)
    {
        sb7::application::onResize(w, h);
    }

private:
    GLuint shader_program = 0;

    Model cat;
    Model wallBox;
    Model goalObj;

    MazeEnv* env = nullptr;
    DQNAgent* agent = nullptr;
    DQNTrainer* trainer = nullptr;

    vmath::vec3 catCenter = vmath::vec3(0.0f, 0.0f, 0.0f);
    float catAutoScale = 1.0f;

    bool training = true;
    int frameCounter = 0;
    bool keys[512] = { false };

    vmath::vec3 camPos = vmath::vec3(0.0f, 8.0f, 10.0f);
    float camYaw = -90.0f;
    float camPitch = -35.0f;

    float camMoveSpeed = 1.0f;
    float camRotSpeed = 70.0f;

    double lastTime = 0.0;
    bool timeInitialized = false;

    void computeModelNormalize(const Model& model, vmath::vec3& center, float& scale)
    {
        if (model.vPositions.empty())
        {
            center = vmath::vec3(0.0f, 0.0f, 0.0f);
            scale = 1.0f;
            return;
        }

        vmath::vec3 mn = model.vPositions[0];
        vmath::vec3 mx = model.vPositions[0];

        for (const auto& p : model.vPositions)
        {
            if (p[0] < mn[0]) mn[0] = p[0];
            if (p[1] < mn[1]) mn[1] = p[1];
            if (p[2] < mn[2]) mn[2] = p[2];

            if (p[0] > mx[0]) mx[0] = p[0];
            if (p[1] > mx[1]) mx[1] = p[1];
            if (p[2] > mx[2]) mx[2] = p[2];
        }

        center = (mn + mx) * 0.5f;

        float sx = mx[0] - mn[0];
        float sy = mx[1] - mn[1];
        float sz = mx[2] - mn[2];

        float maxSize = sx;
        if (sy > maxSize) maxSize = sy;
        if (sz > maxSize) maxSize = sz;

        if (maxSize <= 0.000001f)
            scale = 1.0f;
        else
            scale = 1.0f / maxSize;
    }
};

DECLARE_MAIN(my_application)
