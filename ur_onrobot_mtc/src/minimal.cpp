#include <memory>
#include <thread>

#include <geometry_msgs/msg/pose.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/task_constructor/solvers.h>
#include <moveit/task_constructor/stages.h>
#include <moveit/task_constructor/task.h>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>

static const rclcpp::Logger LOGGER = rclcpp::get_logger("ur_onrobot_mtc");
namespace mtc = moveit::task_constructor;

class MinimalTaskNode
{
public:
  explicit MinimalTaskNode(const rclcpp::NodeOptions& options)
    : node_(std::make_shared<rclcpp::Node>("ur_onrobot_mtc_minimal", options))
  {
  }

  rclcpp::node_interfaces::NodeBaseInterface::SharedPtr getNodeBaseInterface()
  {
    return node_->get_node_base_interface();
  }

  void setupPlanningScene()
  {
    moveit_msgs::msg::CollisionObject object;
    object.id = "object";
    object.header.frame_id = "world";
    object.primitives.resize(1);
    object.primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    object.primitives[0].dimensions = { 0.1, 0.02 };

    geometry_msgs::msg::Pose pose;
    pose.position.x = 0.4;
    pose.position.y = -0.25;
    pose.position.z = 0.1;
    pose.orientation.w = 1.0;

    object.primitive_poses.push_back(pose);
    object.operation = moveit_msgs::msg::CollisionObject::ADD;

    moveit::planning_interface::PlanningSceneInterface planning_scene_interface;
    planning_scene_interface.applyCollisionObject(object);
  }

  void doTask()
  {
    task_ = createTask();

    try
    {
      task_.init();
    }
    catch (mtc::InitStageException& exception)
    {
      RCLCPP_ERROR_STREAM(LOGGER, exception);
      return;
    }

    if (!task_.plan(5))
    {
      RCLCPP_ERROR_STREAM(LOGGER, "Task planning failed");
      return;
    }

    task_.introspection().publishSolution(*task_.solutions().front());
    const auto result = task_.execute(*task_.solutions().front());
    if (result.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS)
    {
      RCLCPP_ERROR_STREAM(LOGGER, "Task execution failed");
    }
  }

private:
  mtc::Task createTask()
  {
    mtc::Task task;
    task.stages()->setName("minimal demo task");
    task.loadRobotModel(node_);

    constexpr auto kArmGroupName = "ur_onrobot_manipulator";
    constexpr auto kHandGroupName = "ur_onrobot_gripper";
    constexpr auto kHandFrame = "gripper_tcp";

    task.setProperty("group", kArmGroupName);
    task.setProperty("eef", kHandGroupName);
    task.setProperty("ik_frame", kHandFrame);

    task.add(std::make_unique<mtc::stages::CurrentState>("current"));

    auto interpolation_planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();
    auto open_hand = std::make_unique<mtc::stages::MoveTo>("open gripper", interpolation_planner);
    open_hand->setGroup(kHandGroupName);
    open_hand->setGoal("open");
    task.add(std::move(open_hand));

    return task;
  }

  mtc::Task task_;
  rclcpp::Node::SharedPtr node_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);

  auto task_node = std::make_shared<MinimalTaskNode>(options);
  rclcpp::executors::MultiThreadedExecutor executor;

  auto spin_thread = std::make_unique<std::thread>([&executor, &task_node]() {
    executor.add_node(task_node->getNodeBaseInterface());
    executor.spin();
    executor.remove_node(task_node->getNodeBaseInterface());
  });

  task_node->setupPlanningScene();
  task_node->doTask();

  rclcpp::shutdown();
  spin_thread->join();
  return 0;
}
