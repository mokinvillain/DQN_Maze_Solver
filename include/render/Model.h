#pragma once
#include <string>
#include <vector>
#include <GL/glad.h>
#include <glm/glm.hpp>
#include <assimp/scene.h>
#include "render/Shader.h"

// ── 정점 ──────────────────────────────────────────────────
struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 texCoords;
};

// ── 텍스처 ────────────────────────────────────────────────
struct Texture {
    unsigned int id   = 0;
    std::string  type;       // "texture_diffuse" | "texture_specular"
    std::string  path;
};

// ── Mesh ──────────────────────────────────────────────────
class Mesh {
public:
    std::vector<Vertex>       vertices;
    std::vector<unsigned int> indices;
    std::vector<Texture>      textures;

    Mesh(std::vector<Vertex> v,
         std::vector<unsigned int> i,
         std::vector<Texture> t);

    void draw(const Shader& shader) const;

private:
    unsigned int VAO, VBO, EBO;
    void setupMesh();
};

// ── Model ─────────────────────────────────────────────────
class Model {
public:
    Model() = default;
    explicit Model(const std::string& path);

    // model 행렬은 호출 측에서 shader에 이미 설정한다고 가정
    void draw(const Shader& shader) const;

    bool isLoaded() const { return loaded_; }

private:
    std::vector<Mesh>    meshes_;
    std::string          directory_;
    std::vector<Texture> texturesLoaded_;
    bool                 loaded_ = false;

    void loadModel(const std::string& path);
    void processNode(aiNode* node, const aiScene* scene);
    Mesh processMesh(aiMesh* mesh, const aiScene* scene);
    std::vector<Texture> loadMaterialTextures(
        aiMaterial* mat, aiTextureType type, const std::string& typeName);
    unsigned int textureFromFile(const std::string& filename);
};
