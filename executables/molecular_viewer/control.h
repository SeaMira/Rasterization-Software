#ifndef MOLECULAR_VIEWER_CONTROL_H
#define MOLECULAR_VIEWER_CONTROL_H

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#include "navigator.h"
#include "render/param.h"
#include "session.h"

namespace viewer
{

/** An option as the viewer shows it. */
struct Option : render::Param
{
    std::string group;                  ///< Where the panels show it.
    std::vector<std::string> versions;  ///< Versions that use it; empty: all of them.
    /** The phone may change it. Not what is of the window, nor what can fill the memory or the disk. */
    bool remote = true;
    /** What has to be done after setting it. */
    enum class Effect { None, Restart, Scene } effect = Effect::None;

    bool usedBy(const std::string& version) const
    {
        return versions.empty() || std::find(versions.begin(), versions.end(), version) != versions.end();
    }
};

/** An order for the viewer. Every value travels as text, whoever sends it. */
struct Command
{
    enum class Action { Set, LoadFile, SaveFile, FitAll, PreviousView, Undo, Redo };
    Action action = Action::Set;
    std::string id;    ///< Set: the option. LoadFile and SaveFile: the path.
    std::string text;  ///< Set: the value.
};

/**
 * Everything that changes the viewer goes through here: the panels, the command line, the files
 * and the phone make the same orders. They wait in a queue, and apply() does them at the
 * start of a frame, in the thread that owns OpenGL.
 *
 * Options are named "section.key". The sections of the scene configurations keep their names,
 * so a saved file also works as --config of the separate programs.
 */
class Control
{
public:
    Control(Session& session, Camera& camera, Navigator& navigator);

    /** From any thread. The orders of a group are undone together. */
    void push(std::vector<Command> group);
    void push(Command command) { push(std::vector<Command>{std::move(command)}); }
    void set(const std::string& id, const std::string& text) { push({Command::Action::Set, id, text}); }

    /** True if an order that waits may take long enough to warn first. */
    bool slowPending();
    /** Does the orders that wait. Those that cannot be done are told in Session::error. */
    void apply();
    /** True if the last apply() gave the camera a place, which a new scene must not change. */
    bool poseGiven() const { return m_poseGiven; }

    /** The options that exist now: the ones of the viewer and those of the live version. */
    std::vector<Option> options() const;
    /** Null if there is no such option now. Valid until the next apply(). */
    const Option* find(const std::string& id);

    /** Changes with every value that is not of the camera: older measurements no longer count. */
    int changeNumber() const { return m_changeNumber; }

    bool canUndo() const { return m_done > 0; }
    bool canRedo() const { return m_done < m_history.size(); }

    /** Reads a file without waiting for the queue. With @p complete, what it does not say goes back to its default. */
    void loadFile(const std::string& path, bool complete);
    void saveFile(const std::string& path) const;

private:
    struct Change { std::string id, before, after; };
    using Changes = std::vector<Change>;

    void addOptions();
    void setNow(const std::string& id, const std::string& text, Changes& changes);
    void remember(Changes&& changes);
    void replay(const Changes& changes, bool backwards);
    void problem(const std::string& text);
    /** True for the options that a version declares, even if it is not the live one. */
    bool belongsToVersion(const std::string& id) const;

    Session& m_session;
    Camera& m_camera;
    Navigator& m_navigator;
    std::vector<Option> m_own;   ///< Those of the viewer; the live version has the others.
    std::vector<Option> m_live;  ///< Cache of the ones of the live version for find().
    int m_liveNumber = -1;
    int m_changeNumber = 0;
    bool m_poseGiven = false;

    std::mutex m_mutex;
    std::vector<std::vector<Command>> m_queue;

    std::vector<Changes> m_history;
    size_t m_done = 0;  ///< Entries of the history that are applied.
    std::chrono::steady_clock::time_point m_lastChange;
};

}  // namespace viewer

#endif
